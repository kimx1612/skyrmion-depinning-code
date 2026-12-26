"""Calculate dissipative tensor statistics from the archived LLG trajectory.
Calculates polar components; does not tune the scalar fit parameter.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--data',type=Path,default=HERE/'data/trajectory_tensor.csv')
ap.add_argument('--out',type=Path,default=HERE/'results/tensor')
a=ap.parse_args(); d=pd.read_csv(a.data)
r=d.r_nm.to_numpy(); x=d.x_nm.to_numpy(); y=d.y_nm.to_numpy()
c=np.divide(x,r,out=np.ones_like(r),where=r>1e-6); s=np.divide(y,r,out=np.zeros_like(r),where=r>1e-6)
xx=d.eta_xx.to_numpy(); yy=d.eta_yy.to_numpy(); xy=d.eta_xy.to_numpy()
rr=xx*c*c+2*xy*c*s+yy*s*s; tt=xx*s*s-2*xy*c*s+yy*c*c
rt=(yy-xx)*c*s+xy*(c*c-s*s)
q=pd.DataFrame({'t_ns':d.t_ns,'r_nm':r,'eta_rr':rr,'eta_tt':tt,'eta_rt':rt,'eta_mean':(rr+tt)/2})
# Sample-weighted mean: same time samples, no fit.
window=q[(q.r_nm>=25)&(q.r_nm<=30)]
print('25-30 nm raw-sample mean:'); print(window[['eta_rr','eta_tt','eta_rt','eta_mean']].mean())
a.out.mkdir(parents=True,exist_ok=True); q.to_csv(a.out/'polar_tensor.csv',index=False)
window[['eta_rr','eta_tt','eta_rt','eta_mean']].mean().to_csv(a.out/'bottleneck_mean.csv',header=['mean'])
