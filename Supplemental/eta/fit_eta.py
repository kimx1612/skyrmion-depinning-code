"""Fit the effective dissipative parameter using the archived radial trajectory.
Units: nm, ns, meV, A/m^2. Historical Zhang-Li velocity conversion is retained.
The measured trajectory is used only as a target; the predicted current sign is
computed from the simulated position at every 50 ps feedback update.
"""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from scipy.special import i0e, i1e
from scipy.optimize import minimize_scalar
from numba import njit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
# Unrounded archived model parameters, from compute.py (2026-12-02).
C, A, W = 234.85148, 16.980516, 29.141787
LAM, CHI = 3.8676878370, 4.9854973679e-11
ALPHA, BETA, J0 = .005, .03, 5.20e9
DT, DR = .05, .005
# Keep the actual control line used in the raw LLG run fixed throughout the fit.
SLOPE = .042731078659542766
RG = np.arange(0, 400 + DR, DR)
z = 2*A*RG/W**2
FG = 2*C/W**2*np.exp(-(RG-A)**2/W**2)*(RG*i0e(z)-A*i1e(z))
FG[0] = 0.

@njit
def rhs(x,y,j,eta):
    r=np.hypot(x,y)
    q=min(r/DR,len(FG)-1.000001); i=int(q); f=q-i
    force=FG[i]*(1-f)+FG[i+1]*f
    gx=force*x/r if r>1e-12 else 0.
    gy=force*y/r if r>1e-12 else 0.
    a=ALPHA*eta; b=BETA*eta; u=-CHI*J0*j
    return ((LAM*(-a*gx+gy)+u*(1+a*b))/(1+a*a),
            (LAM*(-gx-a*gy)+u*(b-a))/(1+a*a))

@njit
def simulate(eta,n):
    p=np.zeros((n,2)); currents=np.ones(n); x=0.; y=0.; h=DT/4
    for k in range(n-1):
        j=1. if k==0 or x+SLOPE*y<=0 else -1.
        currents[k+1]=j
        for _ in range(4):
            ax,ay=rhs(x,y,j,eta)
            bx,by=rhs(x+h*ax/2,y+h*ay/2,j,eta)
            cx,cy=rhs(x+h*bx/2,y+h*by/2,j,eta)
            dx,dy=rhs(x+h*cx,y+h*cy,j,eta)
            x+=h*(ax+2*bx+2*cx+dx)/6
            y+=h*(ay+2*by+2*cy+dy)/6
        p[k+1,0]=x; p[k+1,1]=y
    return p,currents

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=HERE/'data/trajectory.csv')
    ap.add_argument('--out',type=Path,default=HERE/'results/eta_fit')
    args=ap.parse_args()
    d=pd.read_csv(args.data); t=d.t_ns.to_numpy(); target=d.r_nm.to_numpy()
    if not (len(t)==26001 and np.isclose(t[0],0) and np.isclose(t[-1],1300) and np.allclose(np.diff(t),DT) and np.allclose(abs(d.J_A_m2),J0) and np.allclose(d.Q,-1,atol=.2)):
        raise ValueError('Expected the 1300 ns calibration trajectory')
    def loss(e):
        p,_=simulate(e,len(t)); return float(np.sqrt(np.mean((np.linalg.norm(p,axis=1)-target)**2)))
    fit=minimize_scalar(loss,bounds=(1.75,1.95),method='bounded',options={'xatol':1e-6})
    if not fit.success: raise RuntimeError(fit.message)
    p,j=simulate(fit.x,len(t)); radius=np.linalg.norm(p,axis=1)
    p184,_=simulate(1.84,len(t)); r184=np.linalg.norm(p184,axis=1)
    info={'eta_fit':float(fit.x),'rmse_nm':float(fit.fun),'eta_rounded':round(float(fit.x),2),'rmse_eta_1p84_nm':loss(1.84),'alpha':ALPHA,'beta':BETA,'J0_A_m2':J0,'fit_window_ns':[0.,1300.],'feedback_interval_ps':DT*1000,'fixed_switch_slope':SLOPE,'model_parameters':[C,A,W],'lambda':LAM,'chi':CHI,'method':'closed-loop RK4, four substeps per 50 ps, radial RMSE'}
    print(json.dumps(info,indent=2)); args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'fit_result.json').write_text(json.dumps(info,indent=2)+'\n')
    pd.DataFrame({'t_ns':t,'r_llg_nm':target,'x_fit_nm':p[:,0],'y_fit_nm':p[:,1],'r_fit_nm':radius,'r_eta184_nm':r184,'J_fit_A_m2':j*J0}).to_csv(args.out/'fit_trajectory.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    ax.plot(t,target,lw=1.5,label='LLG (archived data)'); ax.plot(t,radius,'--',lw=1.3,label=f'Thiele, eta = {fit.x:.5f}')
    ax.set(xlabel='Time (ns)',ylabel='Radial position (nm)'); ax.legend(frameon=False)
    fig.savefig(args.out/'eta_fit.pdf'); plt.close(fig)

if __name__=='__main__': main()
