from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import i0e,i1e
from scipy.optimize import minimize_scalar,brentq
from scipy.integrate import solve_ivp
from scipy.constants import elementary_charge, physical_constants

out=Path(__file__).resolve().parent
C,a,w=234.851,16.981,29.142
alpha,beta,eta=.01,.03,1.84
ratio_y=.06; ratio_x=.10; eps=alpha*eta; R=80.
Fhat=np.array([-beta*eta,1.]); Fhat/=np.linalg.norm(Fhat)
Ftrans=np.array([Fhat[1],-Fhat[0]])
J90=np.array([[0.,-1.],[1.,0.]])
B=np.array([[-beta*eta,-1.],[1.,-beta*eta]])/np.hypot(1,beta*eta)
def dE(r):
    z=2*a*r/w**2
    return 2*C/w**2*np.exp(-(r-a)**2/w**2)*(r*i0e(z)-a*i1e(z))
rm=minimize_scalar(lambda r:-dE(r),bounds=(.001,R),method='bounded',options={'xatol':1e-12}).x
Fmax=dE(rm); F0x=ratio_x*Fmax; F0y=ratio_y*Fmax
conv=1.76086e11*1.602176634e-22*1e9/(5.8e5*1e-9)/(4*np.pi*(1+eps**2))
# Current reversal: j_x=-j0 sign(x+beta*eta*y); start with +j0.
segments=[]; t0=0.; p0=np.zeros(2); sign=1
for k in range(1000):
    def rhs(t,p):
        r=np.linalg.norm(p)
        g=(dE(r)*p/r if r>1e-12 else np.zeros(2))-sign*F0x*Fhat
        return -conv*(J90@g+eps*g)
    def switching(t,p): return p@Ftrans
    switching.terminal=True; switching.direction=sign
    def escape(t,p): return np.linalg.norm(p)-R
    escape.terminal=True; escape.direction=1
    sol=solve_ivp(rhs,(t0,1000),p0,rtol=1e-11,atol=1e-12,max_step=.04,events=[switching,escape],dense_output=True)
    assert sol.success
    segments.append((sign,sol)); t0=sol.t[-1]; p0=sol.y[:,-1]
    if sol.t_events[1].size: break
    assert sol.t_events[0].size and sol.t[-1]>sol.t[0]
    sign=-sign
assert abs(np.linalg.norm(p0)-R)<1e-7
Tx=t0
switch_t=np.array([s.t[-1] for _,s in segments[:-1]])
switch_p=np.array([s.y[:,-1] for _,s in segments[:-1]]).T
assert np.max(np.abs(switch_p.T@Ftrans))<1e-7
# sample each segment without repeated time boundaries, include final escape.
tx=np.concatenate([np.linspace(s.t[0],s.t[-1],max(200,int((s.t[-1]-s.t[0])*100)),endpoint=i==len(segments)-1) for i,(_,s) in enumerate(segments)])
px=np.concatenate([s.sol(np.linspace(s.t[0],s.t[-1],max(200,int((s.t[-1]-s.t[0])*100)),endpoint=i==len(segments)-1)) for i,(_,s) in enumerate(segments)],axis=1)
jx=np.concatenate([np.full(max(200,int((s.t[-1]-s.t[0])*100)),sign) for sign,s in segments])
# Two-axis optimal current: initial current along +x; radial velocity maximized.
er0=(J90+eps*np.eye(2))@Fhat/np.sqrt(1+eps**2)
phi0=np.arctan2(er0[1],er0[0]); k0=2*C/w**2*np.exp(-a*a/w**2)*(1-a*a/w**2)
def polar_rhs(t,p):
    r,phi=p
    return [conv*(F0y*np.sqrt(1+eps**2)-eps*dE(r)), -conv*(dE(r)/r if r>1e-9 else k0)]
def escape(t,p): return p[0]-R
escape.terminal=True; escape.direction=1
sol=solve_ivp(polar_rhs,(0.,1000.),[0.,phi0],rtol=1e-11,atol=1e-12,max_step=.025,events=escape,dense_output=True)
assert sol.success and len(sol.t_events[0])==1
Txy=sol.t[-1]; ty=np.linspace(0,Txy,max(4001,int(Txy*100)))
r,phi=sol.sol(ty); er=np.array([np.cos(phi),np.sin(phi)])
py=r*er
force_unit=(eps*er-J90@er)/np.sqrt(1+eps**2)
jy=B.T@force_unit
a_c=1+alpha*beta*eta**2
b_c=-(alpha-beta)*eta
expected=-np.array([a_c*er[0]+b_c*er[1],a_c*er[1]-b_c*er[0]])/np.hypot(a_c,b_c)
assert np.allclose(jy,expected,atol=1e-12)
# Initial current points along +x.
assert np.allclose(jy[:,0],[1,0],atol=1e-12)
rx=np.linalg.norm(px,axis=0); ry=np.linalg.norm(py,axis=0)
# Net angular displacement from the first nonzero sample (ignore origin).
phx=np.unwrap(np.arctan2(px[1,1:],px[0,1:]))
turnx=abs(phx[-1]-phi0)/(2*np.pi); turny=abs(phi[-1]-phi0)/(2*np.pi)
g=physical_constants['electron g factor'][0] # use magnitude for STT conversion
# Same g=2 as old figure's current convention; source value via force conversion below.
print('alpha',alpha,'ratio_x',ratio_x,'ratio_y',ratio_y,'rm',rm,'Fmax',Fmax,'Tx',Tx,'Txy',Txy,'turnx',turnx,'turny',turny,'switches',len(switch_t),'time_ratio',Tx/Txy)
print('first switches',switch_t[:5], 'radii',np.linalg.norm(switch_p[:,:5],axis=0))
np.savetxt(out/'single_axis.csv',np.column_stack((tx,px.T,rx,jx,np.zeros_like(jx))),delimiter=',',header='t_ns,x_nm,y_nm,r_nm,jx_over_j0,jy_over_j0',comments='')
np.savetxt(out/'two_axis.csv',np.column_stack((ty,py.T,ry,jy.T)),delimiter=',',header='t_ns,x_nm,y_nm,r_nm,jx_over_j0,jy_over_j0',comments='')
np.savetxt(out/'switches.csv',np.column_stack((switch_t,switch_p.T,np.linalg.norm(switch_p,axis=0))),delimiter=',',header='t_ns,x_nm,y_nm,r_nm',comments='')
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':12,'axes.labelsize':14,'axes.titlesize':13,'axes.linewidth':.85,'xtick.labelsize':11,'ytick.labelsize':11})
cols=['#c24822','#365C96']; th=np.linspace(0,2*np.pi,500)
fig,axs=plt.subplots(1,2,figsize=(8.1,4.55),layout='constrained')
fig.suptitle(r'$\alpha=0.01,\quad\beta=0.03,\quad \eta=1.84$',fontsize=15)
for ax,P,T,N,col,title in zip(axs,(px,py),(Tx,Txy),(turnx,turny),cols,(r'Single axis: $j_0=0.10j_{\rm DC,stat}$',r'Two axes: $j_0=0.06j_{\rm DC,stat}$')):
    ax.plot(R*np.cos(th),R*np.sin(th),'--',color='#86939d',lw=1.05,label=r'$R$')
    ax.plot(rm*np.cos(th),rm*np.sin(th),':',color='#86939d',lw=1.05,label=r'$r_m$')
    ax.plot(*P,color=col,lw=1.35)
    ax.scatter(0,0,c='white',edgecolors='#263C49',s=22,zorder=5)
    ax.scatter(*P[:,-1],c=col,marker='s',s=30,edgecolors='white',linewidth=.6,zorder=6)
    ax.set(xlim=(-86,86),ylim=(-86,86),xlabel='$x$ (nm)',ylabel='$y$ (nm)',aspect='equal',xticks=[-80,-40,0,40,80],yticks=[-80,-40,0,40,80],title=title)
    ax.text(.035,.965,rf'$t_{{\rm esc}}={T:.2f}$ ns'+'\n'+f'{N:.2f} revolutions',transform=ax.transAxes,ha='left',va='top',color=col,fontsize=11,bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=2))
axs[0].plot(switch_p[0],switch_p[1],'o',ms=3.2,color=cols[0],mec='white',mew=.35,zorder=4)
axs[1].legend(loc='lower right',frameon=False,fontsize=10)
fig.savefig(out/'trajectories.png',dpi=300)
plt.close(fig)
fig,ax=plt.subplots(figsize=(6.7,3.55),layout='constrained')
ax.plot(tx,rx,c=cols[0],lw=1.5,label=r'Single axis: $j_0=0.10j_{\rm DC,stat}$')
ax.plot(ty,ry,c=cols[1],lw=1.5,label=r'Two axes: $j_0=0.06j_{\rm DC,stat}$')
ax.axhline(rm,ls=':',lw=1,c='#86939d'); ax.axhline(R,ls='--',lw=1,c='#86939d')
ax.scatter([Tx,Txy],[R,R],c=cols,marker='s',s=24,zorder=4)
ax.set(xlabel='$t$ (ns)',ylabel='$r$ (nm)',xlim=(0,max(Tx,Txy)*1.05),ylim=(0,86)); ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.56,.93),fontsize=11)
fig.savefig(out/'radius.png',dpi=300)
