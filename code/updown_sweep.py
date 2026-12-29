"""H12: quasi-static up/down sweep vs step from rest (JAXLEY HH + SciPy HH cross-check).
Written by Larry, 2026-12-12; small fixes by Claude on request (listed at the bottom of this docstring).

PRE-REGISTRATION (2026-12-12), recorded here BEFORE the first run:

Goal: Determine if the frequency gap in HH is a protocol artifact or a true structural feature.

Analysis of Down Branch (Use ISI rate from fine sweep):
1. If down branch stops firing (rate drops to 0):
   - Last firing rate >= (Floor - 1 Hz): Gap is intact. (Floor = 53.63 Hz for JAXLEY, 52.37 Hz for SciPy).
   - 5 Hz <= Last firing rate < (Floor - 1 Hz): Gap narrows.
   - Last firing rate < 5 Hz: Gap is history-dependent.
2. If down branch does not stop firing before reaching the grid minimum, expand the grid downward.
3. If up branch does not start firing before reaching the grid maximum, expand the grid upward.

Metrics:
- Compare the lowest stable firing rate on the down branch (fine sweep).
- Report the rheobase shift (current difference) between the three protocols separately.

Protocol:
- JAXLEY HH: Up sweep 0.0020 to 0.0100 nA, step 0.0001. Down sweep reversed.
- JAXLEY Fine sweep: Continuous down staircase from 0.0100 to the last firing current, then step 0.00001 down
  to the first non-firing current.
- SciPy HH: Up sweep 4.0 to 12.0 uA/cm^2, step 0.1. Down sweep reversed.
- SciPy Fine sweep: Continuous down staircase from 12.0 to the last firing current, then step 0.01 down.
- Settle time: 300 ms. Run the full fine sweeps again with 1000 ms settle time to compare the last firing point.
- No noise added. Deterministic simulation.

AMENDMENT (2026-12-12, requested by Larry before he had seen any JAXLEY result; Claude's test run had
already shown the SciPy results, where 300 ms and 1000 ms settle disagreed on the last firing point):
- Run the full fine sweeps a third time with 3000 ms settle.
- Settle has CONVERGED when the 1000 ms and 3000 ms runs give the same last firing current and last firing
  rates within 0.1 Hz. Only then are the rules above applied, to the 3000 ms run. If they disagree, no verdict
  is drawn and settle is extended further.

AMENDMENT 2 (2026-12-12, AFTER seeing every result above, JAXLEY included; requested by Larry):
- Observation that prompted it: the coarse down sweep (step 0.0001 nA) stopped at 0.0041 nA while the fine one
  (0.00001) fired down to 0.00393 nA, so the step size itself decides where the down branch ends, and
  51.34 Hz is only an upper bound on its minimum.
- Step-size check: continue the 1000 ms-settle down staircase to the last fine firing current, then step
  10x finer (JAXLEY 0.000001 nA, SciPy 0.001 uA/cm^2) to the next silent point.
- Reported, not judged by the script: last firing current and ISI rate at each of the three step sizes.
  "Step-size converged" = the two finest step sizes give last firing rates within 0.1 Hz. If not converged,
  the finest value is quoted as a tighter upper bound and the exact end of the branch is left to numerical
  continuation. Because this was added after seeing the data, it cannot change which pre-registered branch
  the original 0.00001 result fell in; it only tightens the number.

Claude's fixes (2026-12-12): df_up_s was never defined (NameError in the SciPy printout); added the
pre-registered grid-edge checks (rules 2 and 3) as printed warnings, plus the same check for the bottom of
each fine sweep; the floor - 1 Hz threshold is printed next to each fine-sweep result so the number can be
read against the rule (the script itself draws no conclusion); inset x-range now covers the whole fine sweep
and has a legend; os.chdir to this file's folder so the relative ../results paths always resolve.
Later the same day: figure redrawn as 2x2 (row 2 = zoom panels, so nothing in row 1 is covered), markers only
(lines between a silent and a firing point invented intermediate rates), and `--plot-only` redraws the figure
and the printout from the CSVs without re-simulating (no jaxley needed for that).

Run from anywhere, in the jaxley venv:   python3 updown_sweep.py            (simulate + figure)
                                          python3 updown_sweep.py --plot-only (figure + printout from CSVs)
Writes results/hh_updown_*.csv and results/hh_updown_sweep.png.
"""
import os, io, contextlib
os.environ["JAX_PLATFORM_NAME"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "True"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
PLOT_ONLY = "--plot-only" in sys.argv          # redraw the figure + printout from the CSVs, no simulation

if not PLOT_ONLY:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_platform_name", "cpu")
    jax.config.update("jax_enable_x64", True)

    def _clip(x, a_min=None, a_max=None):
        return jnp.minimum(jnp.maximum(x, a_min if a_min is not None else -jnp.inf), a_max if a_max is not None else jnp.inf)
    jnp.clip = _clip

    import jaxley as jx
    from jaxley.channels import HH as JxHH
from scipy.integrate import odeint

os.chdir(os.path.dirname(os.path.abspath(__file__)))
from spike_counter import midpoint_rate, isi_rate
from measure_real_cells import HH

os.makedirs('../results', exist_ok=True)

DT = 0.025
COUNT_MS = 1000
BURN_IN_MS = 500
BURN_IN_STEPS = int(BURN_IN_MS / DT)
FLOOR_JAXLEY, FLOOR_SCIPY = 53.63, 52.37      # pre-registered step-from-rest floors (ISI)

def make_cell():
    cell = jx.Cell()
    cell.insert(JxHH())
    cell.record("v")
    return cell

def run_jaxley_staircase(currents, settle_ms):
    steps_per_level = int((settle_ms + COUNT_MS) / DT)
    I_staircase = np.concatenate([np.repeat(currents[0], BURN_IN_STEPS), np.repeat(currents, steps_per_level)])
    with contextlib.redirect_stdout(io.StringIO()):          # jaxley prints "Added 1 recordings ..." per cell
        cell = make_cell()
        cell.stimulate(jnp.array(I_staircase))
        v_raw = np.asarray(jx.integrate(cell, delta_t=DT)).ravel()
    assert len(v_raw) in (len(I_staircase), len(I_staircase) + 1), f"Trace length mismatch: {len(v_raw)} vs {len(I_staircase)}"
    v = v_raw[:len(I_staircase)]

    results = []
    for i, I_val in enumerate(currents):
        start_idx = BURN_IN_STEPS + i * steps_per_level + int(settle_ms / DT)
        end_idx = start_idx + int(COUNT_MS / DT)
        seg = v[start_idx:end_idx]
        mid_rate, pp, _ = midpoint_rate(seg, DT)
        rate_hz = isi_rate(seg, DT)[0]
        results.append({'I_nA': I_val, 'rate_Hz': rate_hz, 'pp_mV': pp})
    return pd.DataFrame(results)

if not PLOT_ONLY:
    warnings = []

    # ============================ JAXLEY ============================
    currents_up = np.round(np.arange(0.0020, 0.0101, 0.0001), 5)
    currents_down = currents_up[::-1]

    df_up = run_jaxley_staircase(currents_up, 300)
    df_down = run_jaxley_staircase(currents_down, 300)

    df_up['direction'] = 'up'
    df_down['direction'] = 'down'
    df_jaxley_coarse = pd.concat([df_up, df_down], ignore_index=True)
    df_jaxley_coarse.to_csv('../results/hh_updown_jaxley_coarse.csv', index=False)

    if df_up[df_up['rate_Hz'] > 0].empty:
        warnings.append("JAXLEY: up branch never started firing below 0.0100 nA -> rule 3: expand the grid upward.")

    down_firing = df_jaxley_coarse[(df_jaxley_coarse['direction'] == 'down') & (df_jaxley_coarse['rate_Hz'] > 0)]
    if not down_firing.empty:
        last_firing = down_firing.iloc[-1]
        last_firing_I = last_firing['I_nA']
        if last_firing_I <= currents_down[-1]:
            warnings.append("JAXLEY: down branch still firing at the grid minimum 0.0020 nA -> rule 2: expand the grid downward.")
        idx_last = np.where(currents_down == last_firing_I)[0][0]

        fine_currents = np.round(np.arange(last_firing_I - 0.00001, last_firing_I - 0.0010, -0.00001), 6)
        full_fine_sweep_currents = np.concatenate([currents_down[:idx_last+1], fine_currents])

        df_jaxley_fine = run_jaxley_staircase(full_fine_sweep_currents, 300)
        df_jaxley_fine['direction'] = 'fine'
        df_jaxley_fine.to_csv('../results/hh_updown_jaxley_fine.csv', index=False)

        df_jaxley_1000 = run_jaxley_staircase(full_fine_sweep_currents, 1000)
        df_jaxley_1000['direction'] = 'down_1000'
        df_jaxley_1000.to_csv('../results/hh_updown_jaxley_1000.csv', index=False)

        df_jaxley_3000 = run_jaxley_staircase(full_fine_sweep_currents, 3000)
        df_jaxley_3000['direction'] = 'down_3000'
        df_jaxley_3000.to_csv('../results/hh_updown_jaxley_3000.csv', index=False)

        if df_jaxley_fine['rate_Hz'].iloc[-1] > 0:
            warnings.append(f"JAXLEY: fine sweep still firing at its bottom ({full_fine_sweep_currents[-1]:.5f} nA) -> extend the fine sweep downward.")
    else:
        df_jaxley_fine = pd.DataFrame()
        df_jaxley_1000 = pd.DataFrame()
        df_jaxley_3000 = pd.DataFrame()
        warnings.append("JAXLEY: down branch never fired within the grid.")

    # ============================ SciPy ============================
    m = HH()
    currents_scipy_up = np.round(np.arange(4.0, 12.01, 0.1), 3)
    currents_scipy_down = currents_scipy_up[::-1]

    def run_scipy_step(state0, I_val, settle_ms):
        t = np.arange(0, settle_ms + COUNT_MS, DT)
        sol = odeint(m.ode, state0, t, args=(I_val,))
        settle_idx = int(settle_ms / DT)
        seg = sol[settle_idx:, 0]
        mid_rate, pp, _ = midpoint_rate(seg, DT)
        rate_hz = isi_rate(seg, DT)[0]
        return sol[-1], rate_hz, pp

    state = m.rest()
    results_scipy_up = []
    for I_val in currents_scipy_up:
        state, rate_hz, pp = run_scipy_step(state, I_val, 300)
        results_scipy_up.append({'I_uA_cm2': I_val, 'direction': 'up', 'rate_Hz': rate_hz, 'pp_mV': pp})

    burn_state = m.rest()
    for _ in range(10):
        burn_state, _, _ = run_scipy_step(burn_state, currents_scipy_down[0], 300)

    state = burn_state
    results_scipy_down = []
    for I_val in currents_scipy_down:
        state, rate_hz, pp = run_scipy_step(state, I_val, 300)
        results_scipy_down.append({'I_uA_cm2': I_val, 'direction': 'down', 'rate_Hz': rate_hz, 'pp_mV': pp})

    df_scipy_coarse = pd.DataFrame(results_scipy_up + results_scipy_down)
    df_scipy_coarse.to_csv('../results/hh_updown_scipy_coarse.csv', index=False)
    df_up_s = df_scipy_coarse[df_scipy_coarse['direction'] == 'up']

    if df_up_s[df_up_s['rate_Hz'] > 0].empty:
        warnings.append("SciPy: up branch never started firing below 12.0 uA/cm^2 -> rule 3: expand the grid upward.")

    scipy_down_firing = df_scipy_coarse[(df_scipy_coarse['direction'] == 'down') & (df_scipy_coarse['rate_Hz'] > 0)]
    if not scipy_down_firing.empty:
        scipy_last_firing = scipy_down_firing.iloc[-1]
        scipy_last_firing_I = scipy_last_firing['I_uA_cm2']
        if scipy_last_firing_I <= currents_scipy_down[-1]:
            warnings.append("SciPy: down branch still firing at the grid minimum 4.0 uA/cm^2 -> rule 2: expand the grid downward.")

        fine_currents_s = np.round(np.arange(scipy_last_firing_I - 0.01, scipy_last_firing_I - 0.1, -0.01), 3)
        full_fine_sweep_currents_s = np.concatenate([currents_scipy_down[:np.where(currents_scipy_down == scipy_last_firing_I)[0][0]+1], fine_currents_s])

        state_fine = burn_state
        results_scipy_fine = []
        for I_val in full_fine_sweep_currents_s:
            state_fine, rate_hz, pp = run_scipy_step(state_fine, I_val, 300)
            results_scipy_fine.append({'I_uA_cm2': I_val, 'direction': 'fine', 'rate_Hz': rate_hz, 'pp_mV': pp})
        df_scipy_fine = pd.DataFrame(results_scipy_fine)
        df_scipy_fine.to_csv('../results/hh_updown_scipy_fine.csv', index=False)

        state_1000 = burn_state
        results_scipy_1000 = []
        for I_val in full_fine_sweep_currents_s:
            state_1000, rate_hz, pp = run_scipy_step(state_1000, I_val, 1000)
            results_scipy_1000.append({'I_uA_cm2': I_val, 'direction': 'down_1000', 'rate_Hz': rate_hz, 'pp_mV': pp})
        df_scipy_1000 = pd.DataFrame(results_scipy_1000)
        df_scipy_1000.to_csv('../results/hh_updown_scipy_1000.csv', index=False)

        state_3000 = burn_state
        results_scipy_3000 = []
        for I_val in full_fine_sweep_currents_s:
            state_3000, rate_hz, pp = run_scipy_step(state_3000, I_val, 3000)
            results_scipy_3000.append({'I_uA_cm2': I_val, 'direction': 'down_3000', 'rate_Hz': rate_hz, 'pp_mV': pp})
        df_scipy_3000 = pd.DataFrame(results_scipy_3000)
        df_scipy_3000.to_csv('../results/hh_updown_scipy_3000.csv', index=False)

        if df_scipy_fine['rate_Hz'].iloc[-1] > 0:
            warnings.append(f"SciPy: fine sweep still firing at its bottom ({full_fine_sweep_currents_s[-1]:.3f} uA/cm^2) -> extend the fine sweep downward.")
    else:
        df_scipy_fine = pd.DataFrame()
        df_scipy_1000 = pd.DataFrame()
        df_scipy_3000 = pd.DataFrame()
        warnings.append("SciPy: down branch never fired within the grid.")

    # ---------------- AMENDMENT 2: step-size check (1000 ms settle) ----------------
    SETTLE_U = 1000
    df_jaxley_ultra = pd.DataFrame()
    lf3 = None if df_jaxley_3000.empty else df_jaxley_3000[df_jaxley_3000['rate_Hz'] > 0]
    if lf3 is not None and not lf3.empty:
        I_last_fine = lf3.iloc[-1]['I_nA']
        k = int(np.where(np.isclose(full_fine_sweep_currents, I_last_fine))[0][0])
        ultra = np.round(np.arange(I_last_fine - 0.000001, I_last_fine - 0.0000505, -0.000001), 7)
        seq = np.concatenate([full_fine_sweep_currents[:k + 1], ultra])
        d = run_jaxley_staircase(seq, SETTLE_U)
        df_jaxley_ultra = d.iloc[k:].copy()                    # last fine point + the ultra-fine levels
        df_jaxley_ultra['direction'] = 'ultra'
        df_jaxley_ultra.to_csv('../results/hh_updown_jaxley_ultra.csv', index=False)

    df_scipy_ultra = pd.DataFrame()
    lf3s = None if df_scipy_3000.empty else df_scipy_3000[df_scipy_3000['rate_Hz'] > 0]
    if lf3s is not None and not lf3s.empty:
        I_last_fine_s = lf3s.iloc[-1]['I_uA_cm2']
        ks = int(np.where(np.isclose(full_fine_sweep_currents_s, I_last_fine_s))[0][0])
        ultra_s = np.round(np.arange(I_last_fine_s - 0.001, I_last_fine_s - 0.0505, -0.001), 4)
        st = burn_state
        rows_u = []
        for I_val in np.concatenate([full_fine_sweep_currents_s[:ks + 1], ultra_s]):
            st, rate_hz, pp = run_scipy_step(st, I_val, SETTLE_U)
            rows_u.append({'I_uA_cm2': I_val, 'direction': 'ultra', 'rate_Hz': rate_hz, 'pp_mV': pp})
        df_scipy_ultra = pd.DataFrame(rows_u).iloc[ks:].copy()
        df_scipy_ultra.to_csv('../results/hh_updown_scipy_ultra.csv', index=False)

else:
    warnings = []
    R = '../results/'
    def _opt(name):
        return pd.read_csv(R + name) if os.path.exists(R + name) else pd.DataFrame()
    df_jaxley_coarse = pd.read_csv(R + 'hh_updown_jaxley_coarse.csv')
    df_up = df_jaxley_coarse[df_jaxley_coarse['direction'] == 'up']
    df_jaxley_fine = _opt('hh_updown_jaxley_fine.csv')
    df_jaxley_1000 = _opt('hh_updown_jaxley_1000.csv')
    df_jaxley_3000 = _opt('hh_updown_jaxley_3000.csv')
    df_jaxley_ultra = _opt('hh_updown_jaxley_ultra.csv')
    down_firing = df_jaxley_coarse[(df_jaxley_coarse['direction'] == 'down') & (df_jaxley_coarse['rate_Hz'] > 0)]
    if not down_firing.empty:
        last_firing = down_firing.iloc[-1]
        last_firing_I = last_firing['I_nA']
    df_scipy_coarse = pd.read_csv(R + 'hh_updown_scipy_coarse.csv')
    df_up_s = df_scipy_coarse[df_scipy_coarse['direction'] == 'up']
    df_scipy_fine = _opt('hh_updown_scipy_fine.csv')
    df_scipy_1000 = _opt('hh_updown_scipy_1000.csv')
    df_scipy_3000 = _opt('hh_updown_scipy_3000.csv')
    df_scipy_ultra = _opt('hh_updown_scipy_ultra.csv')
    scipy_down_firing = df_scipy_coarse[(df_scipy_coarse['direction'] == 'down') & (df_scipy_coarse['rate_Hz'] > 0)]
    if not scipy_down_firing.empty:
        scipy_last_firing = scipy_down_firing.iloc[-1]
        scipy_last_firing_I = scipy_last_firing['I_uA_cm2']

# ============================ figure ============================
# Markers only, no connecting lines: a line drawn between a silent point and a firing point would invent the
# intermediate rates that do not exist, which is the error this paper is about. Zooms get their own panels
# (row 2) so nothing in row 1 is covered.
from matplotlib.ticker import MaxNLocator
step_jaxley = np.load('../results/hh_fi_isi_full.npy')
step_scipy = np.load('../results/fi_HH.npy')


def sweep_panels(ax, axz, step, coarse, fine_df, d1000, d3000, ultra_df, col, xlim, zoom_lo, zoom_hi, title, xlabel):
    up = coarse[coarse['direction'] == 'up']
    down = coarse[coarse['direction'] == 'down']
    ax.plot(step[:, 0], step[:, 1], 'k.', ms=4, label='Step from rest')
    ax.plot(up[col], up['rate_Hz'], 'b^', ms=4, label='Quasi-static up')
    ax.plot(down[col], down['rate_Hz'], 'rv', ms=4, label='Quasi-static down (coarse)')
    if not fine_df.empty:
        ax.plot(fine_df[col], fine_df['rate_Hz'], 'g.', ms=3, label='Fine down')
    ax.set_xlim(*xlim); ax.set_ylim(-3, 100)
    ax.set_xlabel(xlabel); ax.set_ylabel('Firing Rate (Hz, ISI)'); ax.set_title(title)
    ax.axvspan(zoom_lo, zoom_hi, color='0.9', zorder=0, label='zoom (row 2)')
    ax.legend(loc='upper left', fontsize=8); ax.grid(True, alpha=0.3)

    axz.plot(step[:, 0], step[:, 1], 'k.', ms=6, label='Step from rest')
    axz.plot(down[col], down['rate_Hz'], 'rv', ms=6, label='Quasi-static down (coarse)')
    for df, sty, ms, lab in ((fine_df, 'g.', 7, 'Fine down, 300 ms settle'),
                             (d1000, 'mx', 6, 'Fine down, 1000 ms settle'),
                             (d3000, 'c+', 8, 'Fine down, 3000 ms settle'),
                             (ultra_df, 'k1', 7, '10x finer step (1000 ms settle)')):
        if not df.empty:
            axz.plot(df[col], df['rate_Hz'], sty, ms=ms, label=lab)
    axz.set_xlim(zoom_lo, zoom_hi); axz.set_ylim(-3, 70)
    axz.xaxis.set_major_locator(MaxNLocator(5))
    axz.set_xlabel(xlabel); axz.set_ylabel('Firing Rate (Hz, ISI)'); axz.set_title(title + ': zoom on the end of the down branch')
    axz.legend(loc='upper left', fontsize=8); axz.grid(True, alpha=0.3)


fig, axes = plt.subplots(2, 2, figsize=(14, 10))
if not df_jaxley_fine.empty:
    sweep_panels(axes[0, 0], axes[1, 0], step_jaxley, df_jaxley_coarse, df_jaxley_fine, df_jaxley_1000, df_jaxley_3000, df_jaxley_ultra,
                 'I_nA', (0.0018, 0.0102), last_firing_I - 0.0010, last_firing_I + 0.0002, 'JAXLEY HH', 'Input Current (nA)')
if not df_scipy_fine.empty:
    sweep_panels(axes[0, 1], axes[1, 1], step_scipy, df_scipy_coarse, df_scipy_fine, df_scipy_1000, df_scipy_3000, df_scipy_ultra,
                 'I_uA_cm2', (4, 12.2), scipy_last_firing_I - 0.1, scipy_last_firing_I + 0.05, 'SciPy HH', 'Input Current (uA/cm^2)')
plt.tight_layout()
plt.savefig('../results/hh_updown_sweep.png', dpi=300)

# ============================ printout (numbers only; the verdict is read against the pre-registration) ============================
def last_firing_of(df):
    f = df[df['rate_Hz'] > 0]
    return None if f.empty else f.iloc[-1]


def settle_report(df300, df1000, df3000, col, fmt, floor):
    """Last firing point at each settle time, and the pre-registered convergence test (amendment):
    1000 ms and 3000 ms must agree on the current and be within 0.1 Hz."""
    rows = []
    for ms, df in ((300, df300), (1000, df1000), (3000, df3000)):
        lf = None if df.empty else last_firing_of(df)
        rows.append((ms, lf))
        if lf is not None:
            print(f"  settle {ms:4d} ms: last firing I = {fmt.format(lf[col])}, rate = {lf['rate_Hz']:.2f} Hz")
    l1, l3 = rows[1][1], rows[2][1]
    if l1 is None or l3 is None:
        print("  settle convergence: cannot be tested (a run has no firing point)")
        return
    same_I = abs(l1[col] - l3[col]) < 1e-9
    d_rate = abs(l1['rate_Hz'] - l3['rate_Hz'])
    ok = same_I and d_rate < 0.1
    print(f"  settle convergence (1000 vs 3000 ms): same current {same_I}, |rate diff| {d_rate:.3f} Hz -> "
          f"{'CONVERGED: read the 3000 ms row against the rules' if ok else 'NOT CONVERGED: no verdict, extend settle'}")
    print(f"  pre-registered thresholds: floor - 1 = {floor - 1:.2f} Hz, history-dependent < 5 Hz")


def stepsize_report(coarse, fine3000, ultra, col, fmt, steps):
    """Amendment 2: last firing point at each step size (numbers only)."""
    cd = coarse[(coarse['direction'] == 'down')]
    out = []
    for lab, df in zip(steps, (cd, fine3000, ultra)):
        lf = None if df.empty else last_firing_of(df)
        out.append(lf)
        if lf is not None:
            print(f"  step {lab}: last firing I = {fmt.format(lf[col])}, rate = {lf['rate_Hz']:.2f} Hz")
    if out[1] is not None and out[2] is not None:
        d = abs(out[1]['rate_Hz'] - out[2]['rate_Hz'])
        print(f"  step-size convergence (two finest): |rate diff| {d:.3f} Hz -> "
              f"{'CONVERGED' if d < 0.1 else 'NOT CONVERGED: finest value is a tighter upper bound only'}")
        if not ultra.empty and ultra['rate_Hz'].iloc[-1] > 0:
            print("  WARNING: still firing at the bottom of the 10x-finer sweep; its true end is lower still.")


onset_jaxley = step_jaxley[step_jaxley[:, 1] > 0][0]
onset_scipy = step_scipy[step_scipy[:, 1] > 0][0]

print("--- JAXLEY ---")
print(f"Step-from-rest onset: I = {onset_jaxley[0]:.4f} nA, rate = {onset_jaxley[1]:.2f} Hz")
if not df_up[df_up['rate_Hz'] > 0].empty:
    first_firing_jaxley = df_up[df_up['rate_Hz'] > 0].iloc[0]
    print(f"Up branch first firing: I = {first_firing_jaxley['I_nA']:.4f} nA, rate = {first_firing_jaxley['rate_Hz']:.2f} Hz")
if not df_jaxley_fine.empty:
    print(f"Coarse down last firing: I = {last_firing_I:.4f} nA, rate = {last_firing['rate_Hz']:.2f} Hz")
    fine_firing = df_jaxley_fine[(df_jaxley_fine['direction'] == 'fine') & (df_jaxley_fine['rate_Hz'] > 0)]
    if not fine_firing.empty:
        last_fine = fine_firing.iloc[-1]
        print(f"Fine down last firing: I = {last_fine['I_nA']:.5f} nA, rate = {last_fine['rate_Hz']:.2f} Hz   "
              f"(pre-registered thresholds: floor - 1 = {FLOOR_JAXLEY - 1:.2f} Hz, history-dependent < 5 Hz)")
settle_report(df_jaxley_fine, df_jaxley_1000, df_jaxley_3000, 'I_nA', '{:.5f} nA', FLOOR_JAXLEY)
stepsize_report(df_jaxley_coarse, df_jaxley_3000, df_jaxley_ultra, 'I_nA', '{:.6f} nA', ('0.0001  ', '0.00001 ', '0.000001'))

print("--- SciPy ---")
print(f"Step-from-rest onset: I = {onset_scipy[0]:.3f} uA/cm^2, rate = {onset_scipy[1]:.2f} Hz")
if not df_up_s[df_up_s['rate_Hz'] > 0].empty:
    first_firing_scipy = df_up_s[df_up_s['rate_Hz'] > 0].iloc[0]
    print(f"Up branch first firing: I = {first_firing_scipy['I_uA_cm2']:.3f} uA/cm^2, rate = {first_firing_scipy['rate_Hz']:.2f} Hz")
if not df_scipy_fine.empty:
    print(f"Coarse down last firing: I = {scipy_last_firing_I:.3f} uA/cm^2, rate = {scipy_last_firing['rate_Hz']:.2f} Hz")
    fine_firing_s = df_scipy_fine[(df_scipy_fine['direction'] == 'fine') & (df_scipy_fine['rate_Hz'] > 0)]
    if not fine_firing_s.empty:
        last_fine_s = fine_firing_s.iloc[-1]
        print(f"Fine down last firing: I = {last_fine_s['I_uA_cm2']:.3f} uA/cm^2, rate = {last_fine_s['rate_Hz']:.2f} Hz   "
              f"(pre-registered thresholds: floor - 1 = {FLOOR_SCIPY - 1:.2f} Hz, history-dependent < 5 Hz)")
settle_report(df_scipy_fine, df_scipy_1000, df_scipy_3000, 'I_uA_cm2', '{:.3f} uA/cm^2', FLOOR_SCIPY)
stepsize_report(df_scipy_coarse, df_scipy_3000, df_scipy_ultra, 'I_uA_cm2', '{:.3f} uA/cm^2', ('0.1  ', '0.01 ', '0.001'))

if warnings:
    print("\n=== WARNINGS (pre-registered grid rules) ===")
    for w in warnings:
        print("  " + w)
print("\nwrote ../results/hh_updown_*.csv and ../results/hh_updown_sweep.png")
