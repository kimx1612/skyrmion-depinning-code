"""Check the plotted threshold currents and orbit matching against archived summaries."""
from pathlib import Path
import ast, json
import numpy as np
import pandas as pd
from scipy.constants import elementary_charge, physical_constants
from scipy.special import i0e, i1e
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parent
ALPHAS = np.array([.005,.01,.015,.02,.03,.04,.05])
ETA, R = 1.84, 80.

def require(ok, label):
    if not np.all(ok): raise ValueError(label)

def close(a,b,label,rtol=1e-12,atol=0):
    require(np.allclose(a,b,rtol=rtol,atol=atol),label)

def read(path): return pd.read_csv(ROOT/path).sort_values('alpha')
def array(path,name):
    for node in ast.parse((ROOT/path).read_text()).body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets):
            return np.array(ast.literal_eval(node.value.args[0]))
    raise ValueError(f'Missing array {name}: {path}')

C,A,W = 234.851,16.981,29.142
def dE(r): return 2*C/W**2*np.exp(-(r-A)**2/W**2)*(r*i0e(2*r*A/W**2)-A*i1e(2*r*A/W**2))
rm=minimize_scalar(lambda r:-dE(r),bounds=(.001,R),method='bounded',options={'xatol':1e-12}).x
Fmax=dE(rm); Ms,L=5.8e5,1e-9
Fnorm=1.76086e11*Fmax*elementary_charge*1e6/(Ms*L)
jdc=elementary_charge*Ms*Fnorm/(2*np.pi*2*.5*physical_constants['Bohr magneton'][0]*np.hypot(1,.03*ETA))
jc=ALPHAS*ETA/np.sqrt(1+(ALPHAS*ETA)**2)*jdc


def escape(path,ref,plot,bound):
    d=read(path)
    close(d.alpha,ALPHAS,path+' alphas')
    require((d.status=='escaped') & (d.r_final_nm>=R) & (d.rmax_nm>=R),path+' escape')
    close(d.Q_final,-1,path+' topology',atol=.2)
    close(d.r_final_nm,np.hypot(d.x_final_nm,d.y_final_nm),path+' radius')
    close(d.t_first_80nm_ns,d.t_end_ns,path+' time')
    require((d.t_end_ns>0)&(d.t_end_ns<=d.Tmax_ns),path+' time limit')
    close(d.J0_A_m2,1.03*d[ref],path+' current')
    close(array(plot,'alpha_mm'),ALPHAS,plot+' alphas')
    close(array(plot,'j_mm'),d.J0_A_m2,plot+' escape array')
    require(d.J0_A_m2>bound,path+' above theory')
    return d.J0_A_m2.to_numpy()/bound


def pinned(path,plot,bound,single=False):
    d=read(path)
    if single:
        d=d.rename(columns={'JUB_A_m2':'ref','Jprep_A_m2':'prepare','prep_status':'prep','status':'status_test','t_ns':'time','rstart_nm':'start','Q':'charge','section_rmean_nm':'mean','section_span_nm':'span','drift_nm_turn':'drift','approach_nm':'progress','Tmax_ns':'limit'})
    else:
        d=d.rename(columns={'Jc_A_m2':'ref','Jprepare_A_m2':'prepare','prepare_status':'prep','test_status':'status_test','test_t_ns':'time','r_start_nm':'start','Q_final':'charge','r_tail_mean_nm':'mean','tail_span_nm':'span','tail_drift_nm_turn':'drift','direction_progress_nm':'progress','Tmax_per_phase_ns':'limit'})
    require(len(d)==14 and not d.duplicated(['alpha','branch']).any(),path+' branch count')
    require(set(d.branch)=={'inner','outer'},path+' branch names')
    require((d.status_test=='orbit_converged') & d.direction_ok & (d.rmax_nm<R),path+' convergence')
    require((d.span<=.02)&(d.drift.abs()<=5e-4)&(d.period_rel_span<=.02)&(d.period_ns>0),path+' tolerance')
    require((d.time>0)&(d.time<=d.limit)&(d.progress>=.02),path+' time/approach')
    close(d.charge,-1,path+' topology',atol=.2)
    close(d.Jtest_A_m2,.97*d.ref,path+' test current')
    close(d.prepare,(1.20 if single else 1.03)*d.ref,path+' preparation current')
    i,o=(d[d.branch==b].set_index('alpha').sort_index() for b in ('inner','outer'))
    close(i.index,ALPHAS,path+' inner alphas'); close(o.index,ALPHAS,path+' outer alphas')
    for k in ('ref','Jtest_A_m2','prepare'): close(i[k],o[k],path+' matched '+k)
    require((i.prep=='not_required')&(o.prep=='target_reached')&(i.start<1)&(o.start>=25.775),path+' initial states')
    mean=(i['mean']+o['mean'])/2; diff=(i['mean']-o['mean']).abs()
    pr=(i.period_ns-o.period_ns).abs()/((i.period_ns+o.period_ns)/2)
    require((diff<=.05)&(pr<=.02)&(i.start<mean)&(mean<o.start),path+' orbit match')
    close(array(plot,'j_pin'),i.Jtest_A_m2,plot+' pinned array')
    require(i.Jtest_A_m2<bound,path+' below theory')
    if single:
        close(i.ref,bound,path+' analytical bound',rtol=1e-10)
        close(array(plot,'jub_pin'),i.ref,plot+' bound array')
    return pd.DataFrame(dict(alpha=ALPHAS,Jtest_A_m2=i.Jtest_A_m2.to_numpy(),inner_mean_nm=i['mean'].to_numpy(),outer_mean_nm=o['mean'].to_numpy(),radius_difference_nm=diff.to_numpy(),relative_period_difference=pr.to_numpy(),inner_time_ns=i.time.to_numpy(),outer_time_ns=o.time.to_numpy())),i.Jtest_A_m2.to_numpy()/bound

xb=np.pi/2*jc
xe=escape('Fig2/data/single_axis_escape.csv','Jref_A_m2','Fig2/fig2.py',xb)
ye=escape('Fig3/data/two_axis_escape.csv','Jc_A_m2','Fig3/fig3.py',jc)
x,xp=pinned('Fig2/data/summary_branches.csv','Fig2/fig2.py',xb,True)
y,yp=pinned('Fig3/data/subcritical_branches.csv','Fig3/fig3.py',jc)
raw=read('Fig2/data/summary_pairs.csv')
require(raw.verdict=='matched_pinned_orbit','single-axis pair verdict')
for a,b in [('alpha','alpha'),('Jtest_A_m2','Jtest_A_m2'),('section_inner_nm','inner_mean_nm'),('section_outer_nm','outer_mean_nm'),('section_diff_nm','radius_difference_nm'),('period_rel_diff','relative_period_difference')]: close(raw[a],x[b],'single-axis pairs '+a,atol=1e-12)
close(raw.JUB_A_m2,xb,'single-axis pair reference',rtol=1e-10)
close(raw.Jprep_A_m2,1.2*raw.JUB_A_m2,'single-axis pair preparation')
partial=read('Fig3/data/subcritical_pairs_partial_20261211.csv')
ypart=y.set_index('alpha').loc[partial.alpha]
require(partial.verdict=='attractor_supported','two-axis historical pair verdict')
for a,b in [('Jtest_A_m2','Jtest_A_m2'),('r_inner_mean_nm','inner_mean_nm'),('r_outer_mean_nm','outer_mean_nm'),('delta_r_nm','radius_difference_nm'),('period_rel_diff','relative_period_difference')]: close(partial[a],ypart[b],'two-axis historical pairs '+a,atol=1e-12)
out=ROOT/'results'; out.mkdir(exist_ok=True)
x.to_csv(out/'single_axis_pairs_verified.csv',index=False); y.to_csv(out/'subcritical_pairs_verified.csv',index=False)
result={'single_axis_escape':len(xe),'single_axis_pinned_points':len(x),'single_axis_pinned_branches':2*len(x),'two_axis_escape':len(ye),'two_axis_pinned_points':len(y),'two_axis_pinned_branches':2*len(y),'r_m_nm':float(rm),'Fmax_meV_nm':float(Fmax),'j_DC_stat_A_m2':float(jdc),'ratios_to_theory':{k:[float(v.min()),float(v.max())] for k,v in [('X_escape',xe),('X_pinned',xp),('XY_escape',ye),('XY_pinned',yp)]},'note':'Consistency check of archived summaries, plotted currents and orbit matching.'}
(out/'threshold_verification.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
