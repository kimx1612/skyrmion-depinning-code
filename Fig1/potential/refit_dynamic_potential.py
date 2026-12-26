"""Fit the effective potential from a constant-current trajectory CSV (r_nm and V_meV or V_J)."""
from pathlib import Path
import argparse,json
import pandas as pd
import numpy as np
from scipy.special import i0e,i1e
from scipy.optimize import curve_fit,minimize_scalar

ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('csv',type=Path)
ap.add_argument('--out',type=Path,required=True); ap.add_argument('--max-radius',type=float)
a=ap.parse_args(); d=pd.read_csv(a.csv)
if 'V_meV' not in d: d['V_meV']=d.V_J/1.602176634e-22
r0=float(d.r_nm.iloc[0]); d=d.dropna(subset=['r_nm','V_meV'])
if a.max_radius is not None: d=d[d.r_nm<=a.max_radius]
# Equal radial-bin weighting, as in the recovered fit_potential.py.
b=d.groupby(np.floor(d.r_nm))[['r_nm','V_meV']].mean()
r=b.r_nm.to_numpy(); v=b.V_meV.to_numpy()
def U(r,C,a,w):return -C*np.exp(-((r-a)/w)**2)*i0e(2*r*a/w**2)
def f(r,C,a,w):return U(r,C,a,w)-U(r0,C,a,w)
p,_=curve_fit(f,r,v,p0=[235,17,29],bounds=([0,0,.5],[np.inf]*3),x_scale='jac',maxfev=20000,ftol=1e-11,xtol=1e-11,gtol=1e-12)
C,A,W=p
def derivative(r):return 2*C/W**2*np.exp(-(r-A)**2/W**2)*(r*i0e(2*r*A/W**2)-A*i1e(2*r*A/W**2))
rm=minimize_scalar(lambda x:-derivative(x),bounds=(0,80),method='bounded').x
info={'C_meV':float(C),'a_nm':float(A),'w_nm':float(W),'RMSE_meV':float(np.sqrt(np.mean((f(r,*p)-v)**2))),'r_m_nm':float(rm),'Fmax_meV_nm':float(derivative(rm)),'source':str(a.csv),'max_radius_nm':a.max_radius,'weighting':'1 nm radial bins'}
a.out.mkdir(parents=True,exist_ok=True);(a.out/'fit_result.json').write_text(json.dumps(info,indent=2)+'\n'); print(json.dumps(info,indent=2))
