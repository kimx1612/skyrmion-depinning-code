"""Fig. 3: two-axis depinning (nm, ns, meV)."""
from pathlib import Path
import csv, sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, Normalize
from matplotlib.transforms import Bbox
from mpl_toolkits.mplot3d import proj3d
from scipy.special import i0e, i1e
from scipy.optimize import minimize_scalar, brentq
from scipy.integrate import solve_ivp
from scipy.spatial import cKDTree
from scipy.constants import elementary_charge, physical_constants
# Parameters and appearance
C, a, w = 234.851, 16.981, 29.142; alpha, beta, eta, ratio, R = .01, .03, 1.84, .06, 80.
eps, J0 = alpha*eta, ratio*3.226024810659769e11; NPOINTS, PANEL_FONT, AXIS_FONT, TICK_FONT = 12, 12, 10.5, 8.5
Ocol, Mcol, pathcol, linecol = '#263C49', '#006A60', '#C44324', '#526879'
rcol, jcol, ubcol, mmcol, refcol = '#187759', '#A66B16', '#343A40', '#3568A8', '#8C9BA3'; jycol, pincol = '#007F92', '#B58129'
cmap = LinearSegmentedColormap.from_list('well', ['#194564','#306D8C','#488F9B','#77A58E'])
# Independent color scale for panel (b); panel (a) is unchanged.
cmap_b = LinearSegmentedColormap.from_list('well_b', ['#90B1C4','#ABC9D7','#C5DDE0','#D4E6E2','#DDEBE4'], N=512)
energy_norm_b = Normalize(vmin=0., vmax=C*np.exp(-a*a/w**2))  # Linear in energy (meV); full well depth
plt.rcParams.update({'font.family':'STIXGeneral','font.size':9,'axes.linewidth':.75,
    'mathtext.fontset':'stix','pdf.fonttype':42,'ps.fonttype':42,'axes.labelsize':AXIS_FONT,
    'xtick.labelsize':TICK_FONT,'ytick.labelsize':TICK_FONT,'xtick.major.size':3,'ytick.major.size':3,
    'font.weight':'normal','axes.labelweight':'normal','axes.titleweight':'normal'})
# Read the latest compatible completed LLG run.
def load_llg(folder):
    with (folder/'summary.csv').open(encoding='utf-8-sig') as f: row, = csv.DictReader(f)
    expected = dict(alpha=alpha,J0_over_Jdc=ratio,J0_A_m2=J0,dt_ps=50.)
    if row['status']!='escaped' or any(not np.isclose(float(row[k]),v,rtol=1e-6,atol=0) for k,v in expected.items()): raise ValueError('Wrong parameters or run not escaped')
    params = dict(tuple(s.strip() for s in line.split('=',1)) for line in (folder/'parameters.txt').read_text().splitlines() if '=' in line)
    expected = dict(Nx=240,Ny=240,d=1e-9,h=1e-9,beta=beta,eta=eta,P=.5,Ms=5.8e5,A=15e-12,D=3.5e-3,K0=8e5,kappa=.05,Rd=30e-9,resc=80e-9,dt=50e-12,Qref=-1.)
    if any(not np.isclose(float(params[k]),v,rtol=1e-6,atol=0) for k,v in expected.items()): raise ValueError('Wrong physical parameters')
    d = np.atleast_1d(np.genfromtxt(folder/'trajectory.csv',delimiter=',',names=True))
    t,x,y,r,jx,jy,q = [d[k] for k in ('t_ns','x_nm','y_nm','r_nm','Jx_A_m2','Jy_A_m2','Q')]
    if (len(t)<2 or not np.all(np.isfinite([t,x,y,r,jx,jy,q])) or not np.isclose(t[0],0)
        or not np.allclose(np.diff(t),.05) or not np.allclose(r,np.hypot(x,y)) or r[0]>=1
        or r[-1]<R or np.any(r[:-1]>=R) or abs(q[0]+1)>.2 or np.any(abs(q-q[0])>.2)
        or not np.allclose(np.hypot(jx,jy),J0,rtol=1e-6,atol=0)
        or not np.isclose(t[-1],float(row['t_first_80nm_ns']))):
        raise ValueError('Invalid trajectory')
    ca,cb = 1+alpha*beta*eta**2, -(alpha-beta)*eta; valid = r[:-1]>=1e-6; valid[0]=False
    xx,yy,rr=x[:-1][valid],y[:-1][valid],r[:-1][valid]; j_expected=-J0*np.array([ca*xx+cb*yy,ca*yy-cb*xx])/(np.hypot(ca,cb)*rr)
    if not np.allclose(np.array([jx[1:][valid],jy[1:][valid]]),j_expected,rtol=1e-6,atol=1e-6*J0): raise ValueError('Wrong two-axis feedback law')
    if not np.allclose([jx[0],jy[0],jx[1],jy[1]],[J0,0,J0,0],rtol=1e-6,atol=1e-6*J0): raise ValueError('Wrong initial current')
    print('LLG:',folder,'escape (ns):',t[-1]); return t,x,y,r,jx,jy
preview = '--preview' in sys.argv
if not preview:
    root = Path(__file__).resolve().parent; roots = {root,Path.cwd(),root/'simulation',Path.cwd()/'simulation',root.parent/'simulation'}
    runs = [Path(sys.argv[1]).expanduser()] if len(sys.argv)>1 else sorted(
        {p.resolve() for b in roots for p in b.glob('LLG_Fig3_XY_*') if p.is_dir()},
        key=lambda p:(p.name,str(p)),reverse=True)
    for folder in runs:
        try: t_llg,x_llg,y_llg,r_llg,jx_llg,jy_llg=load_llg(folder); break
        except (OSError,ValueError,KeyError,TypeError) as exc: print('Skipped:',folder,exc)
    else: raise SystemExit('No matching completed LLG run.')
# Thiele dynamics
Fhat=np.array([-beta*eta,1.]); Fhat/=np.linalg.norm(Fhat)
def E(r): return C*(np.exp(-a*a/w**2)-np.exp(-(r-a)**2/w**2)*i0e(2*a*r/w**2))
def dE(r):
    z=2*a*r/w**2
    return 2*C/w**2*np.exp(-(r-a)**2/w**2)*(r*i0e(z)-a*i1e(z))
rm=minimize_scalar(lambda r:-dE(r),bounds=(.001,R),method='bounded',options={'xatol':1e-12}).x
Fmax=dE(rm); F0=ratio*Fmax; rM=brentq(lambda r:dE(r)-F0,0,rm); conv=1.76086e11*1.602176634e-22*1e9/(5.8e5*1e-9)/(4*np.pi*(1+eps*eps))
J90=np.array([[0.,-1.],[1.,0.]]); B=np.array([[-beta*eta,-1.],[1.,-beta*eta]])/np.hypot(1,beta*eta)
er0=(J90+eps*np.eye(2))@Fhat/np.sqrt(1+eps*eps); phi0=np.arctan2(er0[1],er0[0]); k0=2*C/w**2*np.exp(-a*a/w**2)*(1-a*a/w**2)
def polar_rhs(t,p):
    r,phi=p
    return [conv*(F0*np.sqrt(1+eps*eps)-eps*dE(r)), -conv*(dE(r)/r if r>1e-9 else k0)]
def escape(t,p): return p[0]-R
escape.terminal=True; escape.direction=1
sol=solve_ivp(polar_rhs,(0.,200.),[0.,phi0],rtol=1e-11,atol=1e-12,max_step=.025,events=escape,dense_output=True)
assert sol.success and len(sol.t_events[0])==1; T=float(sol.t[-1]); assert abs(sol.y[0,-1]-R)<1e-8; sample_t=np.linspace(0,T,4001)
def positions(t):
    r,phi=sol.sol(t)
    return np.array([r*np.cos(phi),r*np.sin(phi)])
def force_unit(t):
    phi=sol.sol(t)[1]; er=np.array([np.cos(phi),np.sin(phi)])
    return (eps*er-J90@er)/np.sqrt(1+eps*eps)
path=positions(sample_t); current=B.T@force_unit(sample_t); assert np.max(np.abs(np.linalg.norm(current,axis=0)-1))<1e-12
assert np.allclose(current[:,0],[1,0],atol=1e-12); assert np.all(np.diff(np.linalg.norm(path,axis=0))>0)
r,phi=sol.sol(sample_t); er=np.array([np.cos(phi),np.sin(phi)])
grad=dE(r)*er-F0*force_unit(sample_t); vr=np.sum(-conv*(J90@grad+eps*grad)*er,axis=0)
assert np.max(np.abs(vr-conv*(F0*np.sqrt(1+eps*eps)-eps*dE(r))))<1e-10; print('Thiele escape (ns):',T,'minimum radius',rM)
# Five-panel horizontal layout; positions in inches.
fig=plt.figure(figsize=(7.28,2.40),facecolor='white'); fw,fh=fig.get_size_inches()
def box(x,y,w,h): return [x/fw,y/fh,w/fw,h/fh]
ba=box(.045,.39,1.60,1.60); bd=box(2.12,.515,1.27,1.27); be=box(3.92,1.25,1.36,.66)  # Flatter radius panel
bf=box(3.92,.44,1.36,.50)  # Center the time-series pair
bg=box(5.83,.475,1.36,1.40)  # Taller, vertically centered threshold panel
if preview:
    # True Thiele trajectory and analytical current, NOT an LLG simulation.
    t_llg=sample_t; x_llg,y_llg=path; r_llg=np.hypot(x_llg,y_llg)
# (a): frozen effective energy surfaces.
angles=np.linspace(0,2*np.pi,241); directions=np.stack([np.cos(angles),np.sin(angles)],axis=1); frac=np.linspace(0,1,141)[:,None]
for i,tsnap in [(2,T)]:
    ax=fig.add_axes(ba,projection='3d',computed_zorder=False)
    P=positions(np.linspace(0,tsnap,max(501,int(tsnap*100)))); fd=force_unit(tsnap)
    def Hs(x,y): return E(np.hypot(x,y))-F0*(fd[0]*x+fd[1]*y)
    M=rM*fd; zmin=Hs(*M); rim=np.array([brentq(lambda r:Hs(*(r*v))-178.,0,84.) if Hs(*(84.*v))>178. else 84. for v in directions])
    X=frac*rim*np.cos(angles); Y=frac*rim*np.sin(angles); Z=Hs(X,Y); lim,step,ztop,zbottom=86.,60.,180.,-4.
    xx,yy=np.meshgrid(*[np.linspace(-lim,lim,401)]*2); mask=(np.hypot(xx,yy)>84.)|(Hs(xx,yy)>178.)
    assert np.max(Hs(*P))<178. and np.max(np.linalg.norm(P,axis=0))<=84.; assert max(np.max(abs(X)),np.max(abs(Y)))<lim and ztop>Z.max()
    ax.plot_surface(X,Y,Z,cmap=cmap,norm=PowerNorm(gamma=1.30,vmin=zmin,vmax=Z.max()),rcount=Z.shape[0],ccount=Z.shape[1],linewidth=0,antialiased=False,shade=False,rasterized=True,zorder=1)
    ax.contour(xx,yy,np.ma.masked_where(mask,Hs(xx,yy)),levels=np.linspace(zmin,Z.max(),8)[1:-1],colors='white',linewidths=.55,alpha=.82,zorder=3)
    ax.plot(X[-1],Y[-1],Z[-1],color='white',lw=.75,zorder=4)
    Zp=Hs(*P); ax.plot(*P,Zp,color='white',lw=2.65,zorder=8); ax.plot(*P,Zp,color=pathcol,lw=1.65,zorder=9)
    ax.scatter(0,0,0,s=19,facecolor='white',edgecolor=Ocol,linewidth=.9,depthshade=False,zorder=14)
    ax.scatter(*M,Hs(*M),s=24,marker='D',c=Mcol,edgecolor='white',linewidth=.6,depthshade=False,zorder=15)
    ax.scatter(*P[:,-1],Zp[-1],s=25,marker='s' if i==2 else 'o',c=pathcol,edgecolor='white',linewidth=.7,depthshade=False,zorder=16)
    ax.text2D(.48,.99,r'$E_{\rm eff}$ (meV)',transform=ax.transAxes,ha='center',va='top',fontsize=AXIS_FONT,color=Ocol)
    ax.set(xlabel='$x$ (nm)',ylabel='$y$ (nm)',xlim=(-lim,lim),ylim=(-lim,lim),zlim=(zbottom,ztop))
    ax.set_box_aspect((1,1,.87)); ax.set_proj_type('ortho'); ax.view_init(elev=40,azim=35)
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.pane.set_facecolor((.97,.98,.99,.45)); axis.pane.set_edgecolor((.87,.90,.92,1))
        axis._axinfo['grid'].update(linewidth=.5,color='#d9e0e4')
    ax.tick_params(labelsize=TICK_FONT,pad=0); ax.xaxis.labelpad=ax.yaxis.labelpad=-4; ax.xaxis.label.set_fontsize(9.5); ax.yaxis.label.set_fontsize(9.5)
    tick=min([15,30,80][i],int(lim)); ax.set_xticks([-tick,0,tick]); ax.set_yticks([-tick,0,tick]); ax.set_zticks(np.arange(0,ztop+step*.01,step))
    proj=ax.get_proj(); ox,oy,_=proj3d.proj_transform(0,0,0,proj); mx,my,_=proj3d.proj_transform(*M,Hs(*M),proj); s=1 if ox>=mx else -1
    for label,px,py,col,direction in [('O',ox,oy,Ocol,s),('M',mx,my,Mcol,-s)]:
        ann=ax.annotate(label,(px,py),xytext=(14*direction,-8 if label=='O' else -10),textcoords='offset points',ha='left' if direction>0 else 'right',va='center',color=col,fontsize=9,zorder=18,arrowprops=dict(arrowstyle='-',color=col,lw=.8,shrinkA=2,shrinkB=3.5))
        ann.set_path_effects([pe.withStroke(linewidth=2.,foreground='white')]); ann.arrow_patch.set_path_effects([pe.withStroke(linewidth=1.7,foreground='white')])
# (b): full LLG trajectory, with initial and escape positions only.
ax=fig.add_axes(bd); theta=np.linspace(0,2*np.pi,361)
# Background: contours of the original radial pinning energy, E(r).
lim=max(84.,np.max(abs(np.array([x_llg,y_llg])))+2); xg,yg=np.meshgrid(np.linspace(-lim,lim,301),np.linspace(-lim,lim,301))
Eg=E(np.hypot(xg,yg)); levels=np.arange(20.,161.,20.)
# Panel (b): Fig. 1(d)-style blue-gray to pale cyan-green, linear in energy.
ax.imshow(Eg,extent=(-lim,lim,-lim,lim),origin='lower',interpolation='bilinear',cmap=cmap_b,norm=energy_norm_b,zorder=0)
ax.contour(xg,yg,Eg,levels=[z for z in levels if z not in (120.,160.)],colors='#50798D',linewidths=.65,alpha=.88,zorder=1)
# Sparse labels on the outer contours, in meV; exact positions from E(r).
label_levels=[120.,160.]; label_radii=[brentq(lambda r:E(r)-z,0,lim) for z in label_levels]
# Position energy labels where the actual plotted trajectory leaves room.
obstacles=np.column_stack([x_llg,y_llg]); tree=cKDTree(obstacles)
for z,r in zip(label_levels,label_radii):
    candidates=np.linspace(-np.pi,np.pi,361,endpoint=False)
    arcs=candidates[:,None]+np.linspace(-7/r,7/r,9); pts=r*np.stack([np.cos(arcs),np.sin(arcs)],axis=-1)
    clearance=tree.query(pts)[0].min(axis=1); p=candidates[np.argmax(clearance)]
    cs=ax.contour(xg,yg,Eg,levels=[z],colors='#50798D',linewidths=.65,alpha=.88,zorder=1)
    ax.clabel(cs,manual=[(r*np.cos(p),r*np.sin(p))],inline=True,inline_spacing=2,fmt='%g',fontsize=6.1,colors='#354F60')
for radius,ls,lw in [(R,'--',.75),(rm,':',.85)]: ax.plot(radius*np.cos(theta),radius*np.sin(theta),ls=ls,lw=lw,color='#354F60',zorder=2)
ax.plot(x_llg,y_llg,color=pathcol,lw=1.8,zorder=3,label='Thiele' if preview else 'LLG',path_effects=[pe.withStroke(linewidth=2.65,foreground='white')])
ax.scatter(x_llg[0],y_llg[0],s=14,facecolor='white',edgecolor=Ocol,zorder=4)
ax.scatter(x_llg[-1],y_llg[-1],s=22,marker='s',c=pathcol,edgecolor='white',lw=.65,zorder=5)
ax.text(-.72*rm,-.76*rm,r'$r_m$',fontsize=8,color=linecol,ha='right',va='top',path_effects=[pe.withStroke(linewidth=2.3,foreground='white')])
ax.text(-.64*R,.77*R,r'$R$',fontsize=8,color=linecol,ha='right',va='bottom'); lim=max(84.,np.max(abs(np.array([x_llg,y_llg])))+2)
ax.set(xlim=(-lim,lim),ylim=(-lim,lim),xticks=[-80,0,80],yticks=[-80,0,80],xlabel='$x$ (nm)',ylabel='$y$ (nm)',aspect='equal')
ax.legend(loc='lower right',bbox_to_anchor=(1.0,1.025),frameon=False,fontsize=7.5,handlelength=1.2,borderaxespad=0.)
# (c): theoretical radius and 12 original LLG samples.
ax_e=fig.add_axes(be); ax=ax_e; ax.axhline(rm,color=refcol,ls=':',lw=.75,zorder=0)
ax.text(1.5,rm+2.5,r'$r_m$',ha='left',va='bottom',fontsize=8,color=linecol)
ax.plot(sample_t,np.linalg.norm(path,axis=0),color=rcol,lw=1.25,label='Thiele')
idx=np.unique(np.rint(np.linspace(0,len(t_llg)-1,NPOINTS)).astype(int))
ax.scatter(t_llg[idx],r_llg[idx],s=12,facecolors='none',edgecolors=mmcol,linewidths=.7,zorder=5,label='Samples' if preview else 'LLG')
ax.scatter(T,R,s=18,marker='s',c=pathcol,edgecolor='white',lw=.45,zorder=4); ticks=np.arange(3)*max(50.,10*np.ceil(max(T,t_llg[-1])/20))
ax.set(xlim=(0,ticks[-1]),ylim=(0,max(84.,r_llg.max()+2)),xticks=ticks,yticks=[0,40,80],ylabel='$r$ (nm)'); ax.tick_params(axis='x',labelbottom=False)
ax.legend(loc='upper left',frameon=False,fontsize=6.5,handlelength=.9,ncol=2,columnspacing=.5,handletextpad=.25,borderaxespad=.3)
# (d): both actual LLG current components, aligned with preceding intervals.
ax=fig.add_axes(bf,sharex=ax_e); ax.axhline(0,color='#c7cdd1',lw=.55,zorder=0)
if preview:
    ax.plot(sample_t,current[0],color=jcol,lw=1.25,label='$j_x/j_0$')
    ax.plot(sample_t,current[1],color=jycol,lw=1.25,ls='--',label='$j_y/j_0$')
else:
    ax.stairs(jx_llg[1:]/J0,t_llg,baseline=None,color=jcol,lw=1.25,label='$j_x/j_0$')
    ax.stairs(jy_llg[1:]/J0,t_llg,baseline=None,color=jycol,lw=1.25,linestyle='--',label='$j_y/j_0$')
ax.set(xlim=(0,ticks[-1]),ylim=(-1.22,1.22),xticks=ticks,yticks=[-1,0,1],xlabel='$t$ (ns)',ylabel='$j_{x,y}/j_0$')
ax.legend(loc='lower right',bbox_to_anchor=(1,1.01),ncol=2,frameon=False,fontsize=6.5,handlelength=.9,columnspacing=.5,borderaxespad=0)
# (e): exact rigid-Thiele threshold; seven escape and seven stable-orbit tests.
alpha_mm=np.array([.005,.01,.015,.02,.03,.04,.05])
# Original escape currents (summary(3).csv).
j_mm=np.array([3056942952.5720263,6113109899.650001,9167725820.296738,12220017659.77574,18314552553.609863,24390606309.498856,30442163420.29873])
# Actual 0.97 Jc tests from summary_branches.csv; inner and outer share each current.
j_pin=np.array([2.878868605820257e9,5.757006410349999e9,8.633683539502754e9,1.1508171970856764e10,1.724768541456463e10,2.2969794291469795e10,2.866883351232016e10])
Ms,L,g,Pspin=5.8e5,1e-9,2.,.5; muB=physical_constants['Bohr magneton'][0]; Fmax_norm=1.76086e11*Fmax*elementary_charge*1e6/(Ms*L)
jdc_fit=elementary_charge*Ms*Fmax_norm/(2*np.pi*g*Pspin*muB*np.hypot(1,beta*eta))
def jc(a): return a*eta/np.sqrt(1+(a*eta)**2)*jdc_fit
assert np.all(j_mm>jc(alpha_mm)) and np.all(j_pin<jc(alpha_mm)); aa=np.linspace(0,.052,301); ax=fig.add_axes(bg)
ax.plot(aa,jc(aa)/1e10,color=ubcol,lw=1.6,label='Exact threshold')
ax.scatter(alpha_mm,j_mm/1e10,s=24,facecolors='white',edgecolors=mmcol,linewidth=1.35,zorder=4,label='LLG: escape')
ax.scatter(alpha_mm,j_pin/1e10,s=16,marker='s',facecolors=pincol,edgecolors='white',linewidth=.5,zorder=5,label='LLG: stable orbit')
ax.set(xlim=(0,.0535),ylim=(0,3.4),xticks=[0,.02,.04],yticks=[0,1,2,3],xlabel=r'$\alpha$',ylabel=r'$j_0$ ($10^{10}$ A/m$^2$)')
ax.legend(loc='upper left',frameon=False,fontsize=6.7,handlelength=1.05,borderaxespad=.25,labelspacing=.25)
# Panel letters, aligned by columns.
for label,x,y in [('a',.035,2.01),('b',1.90,2.01),('c',3.67,2.01),('d',3.67,1.03),('e',5.58,2.01)]: fig.text(x/fw,y/fh,f'({label})',fontsize=PANEL_FONT,ha='left',va='bottom')
for ax in fig.axes[1:]:
    ax.tick_params(pad=2,labelsize=TICK_FONT); ax.xaxis.labelpad=ax.yaxis.labelpad=2
if preview: fig.text(.5,-.025,'Layout preview: (b)-(d) use Thiele data; (e) markers are LLG tests.',ha='center',fontsize=7.4,color='#525252')
fig.canvas.draw(); renderer=fig.canvas.get_renderer()
boxes=[fig.get_tightbbox(renderer)]+[label.get_window_extent(renderer).transformed(fig.dpi_scale_trans.inverted()) for ax in fig.axes for label in (ax.xaxis.label,ax.yaxis.label)]
if preview:
    panel=fig.axes[1]; panel_box=panel.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted()).padded(.075)
    fig.savefig('panel_b_3.png',dpi=450,bbox_inches=panel_box)
    fig.savefig('fig3_fig1_matched_preview.png',dpi=220,bbox_inches=Bbox.union(boxes).padded(.04))
else:
    fig.savefig('fig3.pdf',dpi=600,bbox_inches=Bbox.union(boxes).padded(.035)); print('Saved:',Path.cwd()/'fig3.pdf')
plt.show()
