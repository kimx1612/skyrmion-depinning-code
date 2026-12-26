"""Full original pinning well, local tilted well and static depinning."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from matplotlib.ticker import MaxNLocator
from scipy.special import i0e, i1e
from scipy.optimize import minimize_scalar, brentq
from scipy.integrate import solve_ivp
C,a,w=234.851,16.981,29.142; alpha,beta,eta=.05,.03,1.84; q=alpha*eta
Fhat=np.array([-beta*eta,1.]); Fhat/=np.linalg.norm(Fhat)
def U(r): return C*(np.exp(-a*a/w**2)-np.exp(-(r-a)**2/w**2)*i0e(2*a*r/w**2))
def dU(r):
    z=2*a*r/w**2
    return 2*C/w**2*np.exp(-(r-a)**2/w**2)*(r*i0e(z)-a*i1e(z))
def H(x,y,force): return U(np.hypot(x,y))-force*(Fhat[0]*x+Fhat[1]*y)
def grad(p,force):
    r=np.linalg.norm(p)
    return (dU(r)*p/r if r>1e-13 else np.zeros(2))-force*Fhat
rc=minimize_scalar(lambda r:-dU(r),bounds=(.001,80),method='bounded',options={'xatol':1e-12}).x
Fc=dU(rc); F=.25*Fc; rm=brentq(lambda r:dU(r)-F,0,rc); M=rm*Fhat; Pc=rc*Fhat; Hc=U(rc)-Fc*rc
def rhs(t,p):
    g=grad(p,F)
    return -(np.array([-g[1],g[0]])+q*g)/(1+q*q)
def stop(t,p): return np.linalg.norm(p-M)-.12
stop.terminal=True; stop.direction=-1
sol=solve_ivp(rhs,(0,1000),[0,0],rtol=1e-10,atol=1e-11,max_step=.2,events=stop); p=sol.y
# Use the full escape-radius disk for the original well and a local
# disk for the fixed tilt. All positions remain in laboratory coordinates.
angles=np.linspace(0,2*np.pi,121)
cmap=LinearSegmentedColormap.from_list('well',['#194564','#306D8C','#488F9B','#77A58E'])
# Lighter map for planar contours only; identical numerical levels.
contour_cmap=LinearSegmentedColormap.from_list('well_planar',['#A0C0D1','#B4D2DF','#C9E0DF','#DFECE4'])
Ocol='#163244'; Mcol='#00867b'; pathcol='#c24822'; linecol='#325569'
plt.rcParams.update({'font.weight':'normal','axes.titleweight':'normal','axes.labelweight':'normal','font.family':'STIXGeneral','font.size':9,'axes.linewidth':.75,'mathtext.fontset':'stix','pdf.fonttype':42,'ps.fonttype':42,'axes.labelsize':10.5,'xtick.labelsize':8,'ytick.labelsize':8})
fig=plt.figure(figsize=(7.15,3.92),facecolor='white')
gs=fig.add_gridspec(2,3,height_ratios=[1.725,1.23],left=.065,right=.950,top=.951,bottom=.105,hspace=.25,wspace=.15)
def label_positions(cs, requests, bounds, margin):
    xlo,xhi,ylo,yhi=bounds; dx=margin*(xhi-xlo); dy=margin*(yhi-ylo); targets=[]
    for level,target in requests:
        k=int(np.argmin(np.abs(cs.levels-level))); segments=[p for p in cs.allsegs[k] if len(p)]
        if not segments: continue
        pts=np.concatenate(segments)
        inside=(pts[:,0]>xlo+dx)&(pts[:,0]<xhi-dx)&(pts[:,1]>ylo+dy)&(pts[:,1]<yhi-dy); pts=pts[inside]
        if not len(pts): continue
        targets.append(tuple(pts[np.argmin(np.linalg.norm(pts-np.asarray(target),axis=1))]))
    return targets
for j,(force,center,ttl,sub) in enumerate([
    (0,np.zeros(2),'Original well',r'$j_x=0$'),
    (F,M,'Fixed tilt',r'$j_x=0.25j_{\rm DC,stat}$')]):
    ax=fig.add_subplot(gs[0,j],projection='3d',computed_zorder=False)
    if j==0:
        Rplot=80.0; radii=np.linspace(0,Rplot,81); RR,TT=np.meshgrid(radii,angles,indexing='ij')
        X=RR*np.cos(TT);Y=RR*np.sin(TT); Z=H(X,Y,force); norm=PowerNorm(gamma=1.30,vmin=Z.min(),vmax=Z.max())
        x0,x1,y0,y1=-85,85,-85,85; zlim=(0,175); levels=[10,20,40,60,80,100,120,140,160]
        xx=np.linspace(x0,x1,501);yy=np.linspace(y0,y1,501); XX,YY=np.meshgrid(xx,yy)
        ZZ=np.ma.masked_where(np.hypot(XX,YY)>Rplot,H(XX,YY,force))
    else:
        # A slightly tilted clipping boundary: H(x,y,0.85 F) = const.
        # Plot the actual H(x,y,F), not the clipping potential.
        # Fix the highest rim energy at 3 meV on the upstream force axis.
        Fcut=0.85*F; upstream=brentq(lambda r:H(*(-r*Fhat),F)-3.0,0,20)
        rim_level=H(*(-upstream*Fhat),Fcut); cut_center=M.copy(); directions=np.array([np.cos(angles),np.sin(angles)]).T
        rim_r=np.array([brentq(lambda s:H(*(cut_center+s*v),Fcut)-rim_level,0,20) for v in directions])
        frac=np.linspace(0,1,81)[:,None]; X=cut_center[0]+frac*rim_r*np.cos(angles)
        Y=cut_center[1]+frac*rim_r*np.sin(angles); Z=H(X,Y,force); assert np.max(H(*p,Fcut)) < rim_level
        plot_half=max(np.ptp(X),np.ptp(Y))/2+.28; xmid=(X.max()+X.min())/2;ymid=(Y.max()+Y.min())/2
        x0,x1,y0,y1=xmid-plot_half,xmid+plot_half,ymid-plot_half,ymid+plot_half
        norm=PowerNorm(gamma=1.30,vmin=H(*M,force),vmax=Z.max()); zlim=(-2.35,3.25); levels=[-1.5,-1,0,1]
        XX,YY=np.meshgrid(np.linspace(x0,x1,501),np.linspace(y0,y1,501))
        ZZ=np.ma.masked_where(H(XX,YY,Fcut)>rim_level,H(XX,YY,force))
        print('Panel b: energy range',Z.min(),Z.max(),'O-M gap',-H(*M,force),'trajectory covered',np.max(H(*p,Fcut))<rim_level)
    ax.plot_surface(X,Y,Z,cmap=cmap,norm=norm,rcount=Z.shape[0],ccount=Z.shape[1],linewidth=0,antialiased=False,shade=False,alpha=1.0,rasterized=True,zorder=1)
    ax.set_title(f'({chr(97+j)})',loc='left',fontsize=10,pad=2,fontweight='normal')
    ax.text2D(.48,.99,('$E$ (meV)' if j==0 else '$E_{\\rm eff}$ (meV)'),transform=ax.transAxes,ha='center',va='top',fontsize=10.5,color=Ocol)
    ax.set(xlabel='$x$ (nm)',ylabel='$y$ (nm)',xlim=(x0,x1),ylim=(y0,y1),zlim=zlim)
    ax.set_box_aspect((1,1,.90)); ax.view_init(elev=26 if j==0 else 34,azim=-60 if j==0 else 15)
    if j==1: ax.set_proj_type('ortho')
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.pane.set_facecolor((.97,.98,.99,.45));axis.pane.set_edgecolor((.87,.90,.92,1));axis._axinfo['grid']['linewidth']=.55;axis._axinfo['grid']['color']='#d9e0e4'
    ax.tick_params(axis='both',labelsize=8,pad=0); ax.xaxis.labelpad=-2;ax.yaxis.labelpad=-2
    ax.set_zticks([0,40,80,120,160] if j==0 else [-2,-1,0,1,2,3]); ax.set_xticks([-80,0,80] if j==0 else [-4,0,4]); ax.set_yticks([-80,0,80] if j==0 else [0,4,8])
    ax.contour(XX,YY,ZZ,levels=levels,colors='white',linewidths=.9,alpha=.96,zorder=3)
    if j==1:
        # Draw the actual energy at the tilted clipping rim.
        assert np.max(np.abs(H(X[-1],Y[-1],Fcut)-rim_level)) < 1e-9
        assert abs(Z[-1].max()-3.0) < 1e-3; print('Actual rim energy range:',Z[-1].min(),Z[-1].max())
        ax.plot(X[-1],Y[-1],Z[-1],color='white',lw=1.0,zorder=4)
        zp=H(p[0],p[1],force); ax.plot(*p,zp,color='white',lw=3.0,zorder=9); ax.plot(*p,zp,color=pathcol,lw=1.8,zorder=10)
        ax.scatter(*M,H(*M,force),s=46,marker='D',c=Mcol,edgecolor='white',linewidth=.7,depthshade=False,zorder=15)
        ax.text(M[0]+.15,M[1]+.85,H(*M,force)+.25,'M',color=Ocol,fontsize=9,zorder=17)
        ax.text(0,-.65,.6,'O',color=Ocol,fontsize=9,zorder=17)
    ax.scatter(0,0,0,s=42,facecolor='white',edgecolor=Ocol,linewidth=1.35,depthshade=False,zorder=16)
    ax2=fig.add_subplot(gs[1,j])
    # Independent framing for the contours: panel (e) is centered on M.
    display_center=np.zeros(2) if j==0 else M
    # Fill the entire rectangular plotting window, as in panel (f).
    lim=85.0 if j==0 else 7.0; x0,x1=display_center[0]-lim,display_center[0]+lim
    y0,y1=display_center[1]-lim,display_center[1]+lim
    xx=np.linspace(x0,x1,601);yy=np.linspace(y0,y1,601); XX,YY=np.meshgrid(xx,yy);ZZ=H(XX,YY,force)
    norm2=PowerNorm(gamma=1.30,vmin=ZZ.min(),vmax=ZZ.max())
    ax2.contourf(XX,YY,ZZ,levels=np.linspace(ZZ.min()-.01,ZZ.max()+.01,20),cmap=contour_cmap,norm=norm2,antialiased=True)
    if j==0: levels=[10,20,40,60,80,100,120,140,160]
    else: levels=[-1.5,0,1,2,3,5,8,12]
    contours=ax2.contour(XX,YY,ZZ,levels=levels,colors='#416477',linewidths=.75,alpha=.95,linestyles='solid')
    if j==0:
        targets=[]
        for lev,ang in [(40,115),(80,205),(120,145),(160,305)]:
            rlab=brentq(lambda rr:U(rr)-lev,0,100); theta=np.deg2rad(ang)
            targets.append((rlab*np.cos(theta),rlab*np.sin(theta)))
    else:
        targets=label_positions(contours,[(0,(-2.7,6.5)),(3,(3.5,7.8)),(8,(4.8,9.5))],(x0,x1,y0,y1),.09)
    ax2.clabel(contours,manual=targets,fmt='%d',fontsize=7.5,inline=True)
    ax2.set(xlim=(x0,x1),ylim=(y0,y1),aspect='equal',xlabel='$x$ (nm)',ylabel='$y$ (nm)')
    ax2.xaxis.labelpad=2; ax2.yaxis.labelpad=1; ax2.tick_params(pad=2)
    ax2.set_title(f'({chr(100+j)})',loc='left',fontsize=10,pad=2,fontweight='normal')
    ax2.set_xticks([-80,-40,0,40,80] if j==0 else [-6,-3,0,3,6]);ax2.set_yticks([-80,-40,0,40,80] if j==0 else [-2,2,6,10])
    if j==1:
        ax2.plot(*p,color='white',lw=2.6,zorder=5);ax2.plot(*p,color=pathcol,lw=1.5,zorder=6)
        ax2.plot(*M,'D',ms=6,mfc=Mcol,mec='white',zorder=9)
        ax2.annotate('M',M,xytext=(6,7),textcoords='offset points',color=Ocol,weight='normal',zorder=10)
        i=np.argmin(np.linalg.norm(p-np.array([-3.4,2.7])[:,None],axis=0));P=p[:,i];g=grad(P,F);ng=np.linalg.norm(g)
        tang=-np.array([-g[1],g[0]])/ng;down=-g/ng
        # Distinct arrow colors and opaque white outlines make both components
        # visible over the spiral without changing their physical directions.
        for vec,length,color,label,off in [(tang,2.3,'#72419A',r'$v_{\parallel}$',(-12,3)),(down,1.4,'#00665e',r'$v_{\perp}$',(-19,-13))]:
            tip=P+length*vec
            ar=ax2.annotate('',xy=tip,xytext=P,arrowprops=dict(arrowstyle='-|>,head_length=.32,head_width=.18',color=color,lw=1.8,mutation_scale=10,shrinkA=0,shrinkB=0),zorder=11)
            ar.arrow_patch.set_path_effects([pe.Stroke(linewidth=3.3,foreground='white'),pe.Normal()])
            ax2.annotate(label,tip,xytext=off,textcoords='offset points',color=color,fontsize=9,weight='normal',bbox=dict(fc='white',ec='none',alpha=.95,pad=.7),zorder=12)
        b=np.array([5.0,-1.5]);head=b+2.8*Fhat
        ax2.annotate('',xy=head,xytext=b,arrowprops=dict(arrowstyle='-|>',color=Ocol,lw=1.5),zorder=10)
        ax2.annotate(r'$\mathbf{F}$',head,xytext=(5,0),textcoords='offset points',color=Ocol,fontsize=9)
    ax2.plot(0,0,'o',ms=6,mfc='white',mec=Ocol,mew=1.1,zorder=12)
    ax2.annotate('O' if j else 'O = M',(0,0),xytext=(7,-10),textcoords='offset points',color=Ocol,weight='normal',zorder=13,bbox=dict(fc='white',ec='none',alpha=.82,pad=.7))
# (c) A true half surface behind the force-axis section.
# The longitudinal section is the front edge; the near-side half is omitted.
ax=fig.add_subplot(gs[0,2],projection='3d',computed_zorder=False)
trans=np.array([Fhat[1],-Fhat[0]]); svals=np.linspace(-4,50,111); tvals=np.linspace(-33,0,81)
SS,TT=np.meshgrid(svals,tvals); X=SS*Fhat[0]+TT*trans[0]
Y=SS*Fhat[1]+TT*trans[1]; Z=H(X,Y,Fc); norm=PowerNorm(gamma=1.30,vmin=Z.min(),vmax=Z.max())
ax.plot_surface(X,Y,Z,cmap=cmap,norm=norm,rcount=Z.shape[0],ccount=Z.shape[1],
                linewidth=0,antialiased=False,shade=False,alpha=1.0,
                rasterized=True,zorder=1)
ax.contour(X,Y,Z,levels=[-50,-40,-30,-20,0,20,40,60,80,100],
           colors='white',linewidths=.8,alpha=.95,linestyles='solid',zorder=3)
sline=np.linspace(-4,50,1201); xline,yline=sline*Fhat[0],sline*Fhat[1]; zline=H(xline,yline,Fc)
assert np.max(np.diff(zline[sline>=0])) < 1e-9; assert Hc < 0
assert np.min(Z-(U(np.abs(SS))-Fc*SS)) > -1e-8; ax.plot(xline,yline,zline,color='white',lw=2.9,zorder=8)
ax.plot(xline,yline,zline,color=Ocol,lw=1.8,zorder=9)
ax.scatter(0,0,0,s=42,facecolor='white',edgecolor=Ocol,linewidth=1.35,depthshade=False,zorder=16)
ax.scatter(*Pc,Hc,s=46,marker='D',c=Ocol,edgecolor='white',linewidth=.7,depthshade=False,zorder=15)
ax.text(0,-.5,10,'O',color=Ocol,fontsize=8.5,zorder=17)
ax.text(Pc[0],Pc[1]+1,Hc+13,'M = S',color=Ocol,fontsize=8.5,weight='normal',zorder=17)
ax.set_title('(c)',loc='left',fontsize=10,pad=2,fontweight='normal')
ax.text2D(.48,.99,r'$E_{\rm eff}$ (meV)',transform=ax.transAxes,ha='center',va='top',fontsize=10.5,color=Ocol)
ax.set(xlabel='$x$ (nm)',ylabel='$y$ (nm)',xlim=(-37,3),ylim=(-7,52),zlim=(-65,122))
ax.set_box_aspect((.72,1,.94));ax.set_proj_type('ortho');ax.view_init(elev=24,azim=np.degrees(np.arctan2(-Fhat[0],Fhat[1]))+8)
for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
    axis.pane.set_facecolor((.97,.98,.99,.45));axis.pane.set_edgecolor((.87,.90,.92,1));axis._axinfo['grid']['linewidth']=.55;axis._axinfo['grid']['color']='#d9e0e4'
ax.tick_params(axis='both',labelsize=8,pad=0); ax.xaxis.labelpad=-2;ax.yaxis.labelpad=-2
ax.set_xticks([-30,-15,0]);ax.set_yticks([0,20,40]);ax.set_zticks([-60,-20,20,60,100])
# (f) Ordinary 2D contours at exactly the static threshold; no special purple line.
ax=fig.add_subplot(gs[1,2]);x0,x1,y0,y1=-27,27,-4,50
X,Y=np.meshgrid(np.linspace(x0,x1,451),np.linspace(y0,y1,451));Z=H(X,Y,Fc); levels=np.linspace(Z.min(),Z.max(),19)
ax.contourf(X,Y,Z,levels=levels,cmap=contour_cmap,norm=PowerNorm(gamma=1.30,vmin=Z.min(),vmax=Z.max()))
cs2=ax.contour(X,Y,Z,levels=[-60,-50,-40,-30,-20,0,25,50,75,100,125],colors='#416477',linewidths=.75,alpha=.95,linestyles='solid')
targets=label_positions(cs2,[(-50,(13,45)),(-30,(-12,23)),(0,(20,20)),(50,(22,7))],(x0,x1,y0,y1),.09)
ax.clabel(cs2,manual=targets,fmt='%d',fontsize=7.5,inline=True)
ax.plot(xline,yline,color=Ocol,lw=1.0,ls='--',alpha=.9,zorder=5)
ax.plot(0,0,'o',ms=6,mfc='white',mec=Ocol,mew=1.1,zorder=8);ax.annotate('O',(0,0),xytext=(5,4),textcoords='offset points',color=Ocol)
ax.plot(*Pc,'D',ms=6,mfc=Ocol,mec='white',mew=.8,zorder=9)
ax.annotate('M = S',Pc,xytext=(8,-8),textcoords='offset points',fontsize=9,weight='normal',color=Ocol,bbox=dict(fc='white',ec='none',alpha=.88,pad=1.1),zorder=10)
b=np.array([-20.,3.]);ax.annotate('',xy=b+9*Fhat,xytext=b,arrowprops=dict(arrowstyle='-|>',color=Ocol,lw=1.5));ax.text(*(b+9*Fhat+np.array([2.,0.])),r'$\mathbf{F}$',color=Ocol,fontsize=9)
ax.set_title('(f)',loc='left',fontsize=10,pad=2,fontweight='normal')
ax.set(xlim=(x0,x1),ylim=(y0,y1),aspect='equal',xlabel='$x$ (nm)',ylabel='$y$ (nm)')
ax.set_xticks([-20,0,20]);ax.set_yticks([0,10,20,30,40,50]);ax.xaxis.labelpad=2;ax.yaxis.labelpad=1;ax.tick_params(pad=2)
# Retain dark label colours, with a subtle light outline for contrast.
for axis in fig.axes:
    for artist in axis.texts:
        if artist.get_text() in ('O','M','M = S',r'$\mathbf{F}$') and artist.get_color()==Ocol: artist.set_path_effects([pe.withStroke(linewidth=1.8,foreground='#e8f0ef')])
out=Path(__file__).parent
# Include projected axis label extents in the crop.
from matplotlib.transforms import Bbox
fig.canvas.draw(); renderer=fig.canvas.get_renderer(); boxes=[fig.get_tightbbox(renderer)]
for axis in fig.axes:
    for label in (axis.xaxis.label,axis.yaxis.label): boxes.append(label.get_window_extent(renderer).transformed(fig.dpi_scale_trans.inverted()))
box=Bbox.union(boxes).padded(.045); fig.savefig(out/'fig1.pdf',dpi=600,bbox_inches=box)
import subprocess
subprocess.run(['pdftoppm','-r','600','-png','-singlefile',str(out/'fig1.pdf'),str(out/'fig1')],check=True)
from PIL import Image
with Image.open(out/'fig1.png') as im:
    im.thumbnail((1500,1100)); im.save(out/'preview.png')
print('Fmax',Fc,'rc',rc,'M',M,'critical point',Pc,'Hc',Hc)
