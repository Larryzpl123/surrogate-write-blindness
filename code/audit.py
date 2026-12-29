"""Number audit: every headline number the 1.5.0 preprint may quote must be reproduced by a script.

It (1) checks the corrected f-I itself (onset, floor, top, end of oscillation) and that the
surrogates' training data agrees with it, and (2) runs the analysis scripts and verifies each
claimed number appears in their output within tolerance. Exits non-zero if any claim is
unsupported. CA1-style discipline: a script proves each number is produced, not transcribed.
(It cannot catch a wrong sentence with no digit in it -- read the prose for those.)

1.5.0 (2026-12-11). The 1.4.0 claims list (264 Hz, 233 Hz, 12 of 20, 53%, 109 / 104 Hz, 87 Hz,
writable band 55-115) all rested on the 0.030 nA detector-artifact "block" and are REMOVED. The
values below are what the migrated scripts print on the corrected ground truth (criterion B, ISI
rates since the evening of 2026-12-11: hh_fi_isi_full.npy and ISI-rate SciPy curves). The
rewritten manuscript should quote from this list; a number not in it needs a script first.

Run from code/:  python3 audit.py
"""
import subprocess, re, sys, os
import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
import ground_truth as GT

# 1) the corrected f-I, straight from the data
GT.check_training_data()
assert abs(GT.ONSET_I - 0.004) < 1e-9, f"onset moved: {GT.ONSET_I}"
assert abs(GT.I_TOP - 0.098) < 1e-9, f"end of oscillation moved: {GT.I_TOP}"
assert abs(GT.FLOOR - 53.63) < 0.05, f"floor moved: {GT.FLOOR}"
assert abs(GT.TOP - 167.86) < 0.05, f"top moved: {GT.TOP}"
assert float(GT.CURVE_B[GT.CURVE_B[:, 0] > GT.I_TOP, 1].max()) == 0.0, "firing above the end of oscillation"
print(f"data check OK: fires I = {GT.ONSET_I}-{GT.I_TOP} nA, floor {GT.FLOOR:.2f} Hz, top {GT.TOP:.2f} Hz (ISI)")

# 2) result numbers vs script output
SCRIPTS = ["fit_matches.py", "run_surrogate_blindness.py", "run_robustness.py", "run_fix.py",
           "run_quantify.py", "make_excitability_figure.py", "writeblind_by_class.py"]
out = ""
for s in SCRIPTS:
    print("running", s, "...")
    p = subprocess.run([sys.executable, s], capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stdout[-2000:], p.stderr[-2000:]); sys.exit(f"{s} failed")
    out += p.stdout
vals = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", out)]
has = lambda v, tol: any(abs(n - v) <= tol for n in vals)

# (value, description, tolerance)
CLAIMS = [
    (0.965, "sigmoid x affine in-band R^2", 0.005),
    (1.0,   "monotone interpolator in-band R^2", 0.005),
    (0.67,  "logistic in-band R^2", 0.01),
    (85.97, "network true residual, criterion B, ISI (Hz)", 0.05),
    (85.95, "network true residual, criterion A side column (Hz)", 0.05),
    (84.85, "error of the 8 gap cells alone (Hz)", 0.05),
    (88.42, "robustness max true residual (Hz)", 0.05),
    (8,     "cells >20 Hz wrong out of 20", 0.5),
    (118.4, "125 Hz cells: real HH delivers (Hz)", 0.05),
    (96.2,  "mean per-code error, U[0,120] (Hz)", 0.05),
    (97.9,  "median per-code error, U[0,120] (Hz)", 0.05),
    (52.3,  "percent of cells silently mis-written, U[0,120]", 0.05),
    (100.0, "percent of U[0,120] codes with any silent error", 0.05),
    (52.4,  "classic HH floor, SciPy, ISI (Hz)", 0.05),
    (66.9,  "CS Type-II floor, ISI (Hz)", 0.05),
    (2.5,   "CS Type-I floor, ISI (Hz)", 0.05),
    (5.9,   "Wang-Buzsaki floor, ISI (Hz)", 0.05),
    (158.1, "binary code A=50 Hz mean true error (Hz)", 0.05),
    (173.9, "binary code A=55 Hz mean true error (Hz)", 0.05),
    (28.4,  "binary code A=65 Hz mean true error (Hz)", 0.05),
    (22.8,  "binary code A=70 Hz mean true error (Hz)", 0.05),
]
bad = [(v, c) for v, c, t in CLAIMS if not has(v, t)]
if bad:
    print("\nUNSUPPORTED (not reproduced by any script output):")
    for v, c in bad:
        print(f"  {v}  ({c})")
    sys.exit(1)
print(f"\nAUDIT OK: corrected f-I + all {len(CLAIMS)} result numbers reproduced by the scripts.")
