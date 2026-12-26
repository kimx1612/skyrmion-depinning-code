import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import least_squares
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent.parent
out=Path(__file__).resolve().parent
old=pd.read_csv(root/'thiele_llg_comparison.csv')
d=pd.read_csv(root/'trajectory(1).csv')
# Recover the previously used model potential from the archived theoretical curve.
r=old.r_ideal_nm.to_numpy(); V=old.V_ideal_meV.to_numpy(); ind=np.argsort(r)
rg=np.arange(0,115.4,0.025)
U=CubicSpline(rg,np.interp(rg,r[ind],V[ind]),bc_type=((1,0),'not-a-knot'))
eta0=1.709992839786; beta=.03; dt=.05
# Recover conversion coefficients from the previous theoretical x-y trajectory, not new LLG data.
xy=old[['x_50ps_nm','y_50ps_nm']].to_numpy(); js=old.J_50ps_A_m2.to_numpy()/5.2e9
idx=np.arange(0,len(xy)-1,5); z=xy[idx]; j=js[idx+1]; target=xy[idx+1]
a=.005*eta0; b=beta*eta0
B=np.array([[-a,1],[-1,-a]])/(1+a*a); drive=np.array([1+a*b,b-a])/(1+a*a)
def old_rhs(z,j,lam,u):
    r=np.linalg.norm(z,axis=1)
    grad=U(r,1)[:,None]*z/np.maximum(r,1e-20)[:,None]
    return lam*(grad@B.T)+u*j[:,None]*drive

def residual(p):
    k1=old_rhs(z,j,*p);k2=old_rhs(z+dt*k1/2,j,*p);k3=old_rhs(z+dt*k2/2,j,*p);k4=old_rhs(z+dt*k3,j,*p)
    return (z+dt*(k1+2*k2+2*k3+k4)/6-target).ravel()
fit=least_squares(residual,[3.868,-.259246],xtol=1e-13,ftol=1e-13,gtol=1e-13)
lam,uold=fit.x
print('Recovered coefficients:',lam,uold,'one-step coordinate RMSE',np.sqrt(np.mean(fit.fun**2)))
# Transform independently measured tensor to the local polar basis.
r=d.r_nm.to_numpy(); x=d.x_nm.to_numpy(); y=d.y_nm.to_numpy()
c=np.divide(x,r,out=np.ones_like(r),where=r>1e-6);s=np.divide(y,r,out=np.zeros_like(r),where=r>1e-6)
xx=d.eta_xx.to_numpy();yy=d.eta_yy.to_numpy();xyD=d.eta_xy.to_numpy()
rr=xx*c*c+2*xyD*c*s+yy*s*s;tt=xx*s*s-2*xyD*c*s+yy*c*c;rt=(yy-xx)*c*s+xyD*(c*c-s*s)
# Radial bin averages; no fit to the dynamical position or escape time.
step=.25; k=np.floor(r/step).astype(int)
pdprof=pd.DataFrame({'r':r,'rr':rr,'tt':tt,'rt':rt,'mean':(rr+tt)/2,'bin':k}).groupby('bin').mean()
prof=pd.concat([pd.DataFrame({'r':[0.],'rr':[xx[0]],'tt':[yy[0]],'rt':[0.],'mean':[d.eta_mean.iloc[0]]}),pdprof],ignore_index=True)
prof.to_csv(out/'eta_radial_profile.csv',index=False)
# Interpolate measured eta(r); clamp at the measured endpoint.
Rgrid=np.arange(0,115.4,.005)
fgrid=U(Rgrid,1); fgrid[0]=0
Dgrid=np.array([PchipInterpolator(prof.r,prof[v])(np.clip(Rgrid,0,prof.r.iloc[-1])) for v in ['rr','tt','rt','mean']]).T
# Use a compiled RK4 solver, independent closed-loop feedback at the original fixed switching slope.
from numba import njit
@njit
def rhs(x,y,J,a,u,mode):
    r=np.hypot(x,y); q=min(r/.005,len(Rgrid)-1.000001); i=int(q); f=q-i
    gr=fgrid[i]*(1-f)+fgrid[i+1]*f
    c=x/r if r>1e-12 else 1.;s=y/r if r>1e-12 else 0.
    if mode==0: dx=eta0;dy=eta0;dxy=0.
    elif mode==1: dx=1.84;dy=1.84;dxy=0.
    elif mode==2:
        dx=Dgrid[i,3]*(1-f)+Dgrid[i+1,3]*f;dy=dx;dxy=0.
    else:
        A=Dgrid[i,0]*(1-f)+Dgrid[i+1,0]*f;B=Dgrid[i,1]*(1-f)+Dgrid[i+1,1]*f;C=Dgrid[i,2]*(1-f)+Dgrid[i+1,2]*f
        dx=A*c*c+B*s*s-2*C*c*s;dy=A*s*s+B*c*c+2*C*c*s;dxy=(A-B)*c*s+C*(c*c-s*s)
    # [alpha D + K] v = [beta D + K] u - lambda grad U, K=[[0,1],[-1,0]].
    ux=u*J
    fx=beta*dx*ux-lam*gr*c;fy=(beta*dxy-1)*ux-lam*gr*s
    det=1+a*a*(dx*dy-dxy*dxy)
    return (a*dy*fx-(1+a*dxy)*fy)/det, ((1-a*dxy)*fx+a*dx*fy)/det
@njit
def solve(alpha,u,mode,n,stop):
    p=np.zeros((n+1,2));j=np.ones(n+1);c=(beta-alpha)*eta0/(1+alpha*beta*eta0**2)
    for i in range(n):
        x,y=p[i];J=1. if i==0 or x+c*y<=0 else -1.
        j[i+1]=J
        h=dt/4
        for _ in range(4):
            a,b=rhs(x,y,J,alpha,u,mode);cc,dd=rhs(x+h*a/2,y+h*b/2,J,alpha,u,mode);e,f=rhs(x+h*cc/2,y+h*dd/2,J,alpha,u,mode);g,k=rhs(x+h*e,y+h*f,J,alpha,u,mode)
            x+=h*(a+2*cc+2*e+g)/6;y+=h*(b+2*dd+2*f+k)/6
        p[i+1,0]=x;p[i+1,1]=y
        if stop and np.hypot(x,y)>=80: return p[:i+2],j[:i+2]
    return p,j
# Reproduction check of old fixed eta theoretical curve on the common pre-escape interval.
p,j=solve(.005,uold,0,len(old)-1,True);rad=np.linalg.norm(p,axis=1);print('Old model r RMSE',np.sqrt(np.mean((rad-old.r_50ps_nm.to_numpy()[:len(p)])**2)),'escape time',dt*(len(p)-1))
models=[('fixed_171','Thiele: fixed eta = 1.71'),('fixed_184','Thiele: fixed eta = 1.84'),('scalar','Thiele: measured mean eta(r)'),('tensor','Thiele: measured tensor eta(r)')]
result={}; metrics=[]
for mode,(key,label) in enumerate(models):
    p,j=solve(.01,2*uold,mode,20000,True);t=np.arange(len(p))*dt; rad=np.linalg.norm(p,axis=1);result[key]=(t,p,rad,j)
    n=min(len(d),len(t));m=d.r_nm.to_numpy()[:n];diff=rad[:n]-m
    esc=t[-1] if rad[-1]>=80 else np.nan
    metrics.append(dict(model=key,t_escape_ns=esc,radial_RMSE_common_nm=np.sqrt(np.mean(diff**2)),xy_RMSE_common_nm=np.sqrt(np.mean(np.sum((p[:n]-d[['x_nm','y_nm']].to_numpy()[:n])**2,axis=1))),common_end_ns=t[n-1],r_300ns=rad[6000],r_500ns=rad[10000] if len(rad)>10000 else np.nan,r_700ns=rad[14000] if len(rad)>14000 else np.nan))
    pd.DataFrame({'t_ns':t,'x_nm':p[:,0],'y_nm':p[:,1],'r_nm':rad,'J_A_m2':j*1.04e10}).to_csv(out/f'{key}.csv',index=False)
print(pd.DataFrame(metrics).to_string(index=False));pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
# Comparison on common time axes, and stop each solution at the escape criterion.
plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','path.simplify':False})
def finish(name):
    plt.tight_layout();plt.savefig(out/(name+'.png'),dpi=170,bbox_inches='tight');plt.savefig(out/(name+'.svg'),bbox_inches='tight');plt.close()
plt.figure(figsize=(10,5.8));plt.plot(d.t_ns,d.r_nm,lw=2.2,label='LLG simulation')
for key,label in models:
    t,p,rad,j=result[key];plt.plot(t,rad,lw=1.6,ls='--' if key.startswith('fixed') else '-.',label=label)
plt.axhline(80,ls=':',lw=1,label='Escape criterion');plt.xlabel('Time (ns)');plt.ylabel('Radial displacement (nm)');plt.xlim(0,max(750,max(t[-1] for t,*_ in result.values())+10));plt.ylim(0,83);plt.title('Feedback depinning: theory vs LLG (alpha = 0.01)');plt.legend(fontsize=10,loc='upper left');plt.grid(alpha=.2);finish('radius_comparison')
# Radius error comparison up to each model's escape.
plt.figure(figsize=(10,5));
for key,label in models:
    t,p,rad,j=result[key];n=min(len(d),len(t));plt.plot(t[:n],rad[:n]-d.r_nm.to_numpy()[:n],label=label,lw=1.4)
plt.axhline(0,ls=':',lw=1);plt.xlabel('Time (ns)');plt.ylabel('Theory - LLG radius (nm)');plt.title('Radial error at identical time');plt.legend(fontsize=10);plt.grid(alpha=.2);finish('radius_error')
# XY plots on matched time windows (not time-shifted or restarted).
for lo,hi in [(200,300),(400,500),(600,700),(700,728.9)]:
    plt.figure(figsize=(8,8));m=(d.t_ns>=lo)&(d.t_ns<=hi);plt.plot(d.x_nm[m],d.y_nm[m],label='LLG simulation',lw=1.6,marker='o',markevery=[-1],ms=5)
    for key,label in [models[2],models[3]]:
        t,p,rad,j=result[key];m=(t>=lo)&(t<=hi)
        if np.any(m):plt.plot(p[m,0],p[m,1],ls='--' if key=='scalar' else '-.',label=label,lw=1.3,marker='o',markevery=[-1],ms=4)
    plt.xlabel('x (nm)');plt.ylabel('y (nm)');plt.title(f'Trajectories at identical time: {lo:g}-{hi:g} ns');plt.axis('equal');plt.legend(fontsize=10);plt.grid(alpha=.2);finish(f'xy_{lo:g}-{hi:g}ns')
