"""Is firing just above the fold sustained, or a long transient? Check run of 2026-12-12 (SciPy classic HH).

Rinzel & Miller (1980) put the fold of periodic orbits at I ~ 6.2647 uA/cm^2; updown_sweep.py still fired at 6.261.
This walks a 0.001 staircase down from 6.27 with tight tolerances (rtol 1e-9, atol 1e-11), holds each level for 40 s,
and prints the ISI rate in four windows of the hold. A transient would show a drifting rate or stop inside the hold.
Result (results/check_fold_hold_20261212.log): constant to 0.01 Hz at every level down to 6.261, silent at 6.260.

Run from code/ (about 3 minutes):   python3 check_fold_hold.py
"""
import numpy as np, sys
from scipy.integrate import odeint
from measure_real_cells import HH
from spike_counter import midpoint_rate, isi_rate
m=HH(); dt=0.05
def run(s,I,T): 
    sol=odeint(m.ode,s,np.arange(0,T,dt),args=(I,),rtol=1e-9,atol=1e-11); return sol
s=m.rest()
s=run(s,12.0,2000)[-1]
for I in np.round(np.arange(11.9,6.299,-0.1),3): s=run(s,I,1300)[-1]
for I in np.round(np.arange(6.29,6.2699,-0.01),3): s=run(s,I,2000)[-1]
print("tight tolerances (rtol 1e-9). staircase 0.001 down from 6.27, 3 s per level, then HOLD 40 s")
out={}
I=6.270
for tgt in [6.266,6.265,6.264,6.263,6.262,6.261,6.260]:
    while I>tgt+1e-9:
        I=round(I-0.001,3); s=run(s,I,3000)[-1]
    sol=run(s,I,40000); V=sol[:,0]
    segs=[V[int(a/dt):int(b/dt)] for a,b in ((0,2000),(8000,10000),(18000,20000),(38000,40000))]
    r=[isi_rate(x,dt)[0] if midpoint_rate(x,dt)[0]>0 else 0.0 for x in segs]
    print(f"I={I:.3f}  ISI rate at 0-2s / 8-10s / 18-20s / 38-40s: "+" / ".join(f"{x:6.2f}" for x in r), flush=True)
    if r[-1]==0: break      # fell to rest: state is no longer on the cycle
    s=sol[-1]
