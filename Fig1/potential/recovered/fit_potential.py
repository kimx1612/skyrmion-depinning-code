from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib
SHOW = '--no-show' not in sys.argv
if not SHOW:
    matplotlib.use('Agg')
    sys.argv.remove('--no-show')
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.special import i0e, i1e

MEV = 1.602176634e-22  # J/meV
FORCE = 0.1602176634  # pN per (meV/nm)

# Energy in meV, length in nm.
def U(r, C, a, w):
    z = 2*r*a/w**2
    return -C*np.exp(-((r-a)/w)**2)*i0e(z)


def F(r, C, a, w):
    z = 2*r*a/w**2
    return -2*C/w**2*np.exp(-((r-a)/w)**2)*(r*i0e(z)-a*i1e(z))


def fit(r, e, p0, r0=None):
    model = U if r0 is None else lambda r,C,a,w: U(r,C,a,w)-U(r0,C,a,w)
    p, _ = curve_fit(model, r, e, p0=p0,
                     bounds=([0,0,0.5], [np.inf,np.inf,np.inf]),
                     x_scale='jac', maxfev=20000,
                     ftol=1e-11, xtol=1e-11, gtol=1e-12)
    rmse = np.sqrt(np.mean((model(r,*p)-e)**2))
    return p, rmse


def read_mev(path):
    data = pd.read_csv(path)
    for col in list(data.columns):
        if col.endswith('_J'):
            data[col] = data[col]/MEV
    data = data.rename(columns=lambda c: c[:-2]+'_meV' if c.endswith('_J') else c)
    data.to_csv(path.with_name(path.stem+'_meV.csv'), index=False)
    return data


def main():
    # Default: latest simulation beside this script, not the shell working directory.
    base = Path(__file__).resolve().parent
    if len(sys.argv) > 1:
        root = Path(sys.argv[1]).expanduser().resolve()
    else:
        root = max((p for p in base.glob('pinning_*')
                    if p.is_dir() and any(p.glob('Rd*nm/rigid.csv'))),
                   key=lambda p: p.stat().st_mtime, default=None)
    if root is None or not root.is_dir():
        raise SystemExit('Usage: python3 fit_potential.py <simulation_directory>')

    # Accept either a simulation root or an individual Rd30nm folder.
    folders = [root] if (root/'rigid.csv').is_file() else sorted(root.glob('Rd*nm'))
    print('Reading:', root)
    rows = []
    for folder in folders:
        if not (folder/'rigid.csv').is_file():
            continue
        rd = int(folder.name[2:-2])
        rigid = read_mev(folder/'rigid.csv').dropna(subset=['shift_nm','Edef_meV'])
        static = read_mev(folder/'relaxed.csv').iloc[0]
        dyn_path = folder/'dynamic.csv'
        dyn = read_mev(dyn_path) if dyn_path.is_file() else None
        r = rigid.shift_nm.to_numpy()
        e = rigid.Edef_meV.to_numpy()
        r0, Rsk = static.r_nm, static.R_nm
        p0 = [max(1e-6,-3*e.min()), Rsk, rd]
        p, err = fit(r,e,p0)
        C,a,w = p
        rg = np.linspace(0,r.max(),2001)
        ug, fg = U(rg,*p), F(rg,*p)
        imin = np.argmin(ug)
        record = dict(Rd_nm=rd,C_meV=C,a_nm=a,w_nm=w,
                      rmin_nm=rg[imin],depth_meV=-ug[imin],RMSE_meV=err,
                      k0_meV_nm2=2*C/w**2*np.exp(-(a/w)**2)*(1-(a/w)**2),
                      kmin_meV_nm2=-np.gradient(fg,rg)[imin],
                      Fout_max_pN=np.max(-fg)*FORCE,relaxed_r0_nm=r0)
        curve = dict(r_nm=rg,U_rigid_meV=ug,
                     V_rigid_meV=ug-U(r0,*p),F_rigid_meV_nm=fg,
                     F_rigid_pN=fg*FORCE)

        fig, ax = plt.subplots(1,3,figsize=(13,4))
        ax[0].plot(r,e,'.',ms=3,label='Rigid data')
        ax[0].plot(rg,ug,'-',label='Rigid fit')
        ax[0].set(xlabel='r (nm)',ylabel='U (meV)')
        ax[0].legend()

        if dyn is not None:
            dyn = dyn.dropna(subset=['r_nm','V_meV','dEdef_meV','dEhom_meV'])
        rref = dyn.r_nm.iloc[0] if dyn is not None and len(dyn) else r0
        curve['V_rigid_meV'] = ug-U(rref,*p)
        ax[1].plot(rg,curve['V_rigid_meV'],'k--',label='Rigid fit')
        ax[2].plot(rg,fg*FORCE,label='Rigid fit')

        if dyn is not None and len(dyn):
            # All energy changes use the initial dynamic state as reference.
            for col,label in [('V_meV','Total'),('dEdef_meV','Defect'),('dEhom_meV','Internal')]:
                ax[1].plot(dyn.r_nm,dyn[col],'.-',ms=2,lw=0.8,label=label)
            result = folder/'dynamic_result.csv'
            status = pd.read_csv(result).status.iloc[-1] if result.is_file() else 'unknown'
            record['dynamic_status'] = status
            # Fit a completed escape only; weight distance bins equally.
            bins = dyn.groupby(np.floor(dyn.r_nm))[['r_nm','V_meV']].mean()
            if status == 'escaped' and len(bins) >= 8:
                try:
                    q, de = fit(bins.r_nm.to_numpy(),bins.V_meV.to_numpy(),p,rref)
                    v = U(rg,*q)-U(rref,*q)
                    f = F(rg,*q)
                    # Do not silently present a driven trajectory fit as a static potential.
                    curve.update(V_dynamic_fit_meV=v,F_dynamic_fit_meV_nm=f,
                                 F_dynamic_fit_pN=f*FORCE)
                    record.update(dynamic_C_meV=q[0],dynamic_a_nm=q[1],dynamic_w_nm=q[2],
                                  dynamic_RMSE_meV=de)
                    ax[1].plot(rg,v,':',lw=2,label='Dynamic total fit')
                    ax[2].plot(rg,f*FORCE,':',label='Dynamic total fit')
                except (RuntimeError,ValueError) as exc:
                    print('Dynamic fit failed:',exc)
            else:
                print('Dynamic fit skipped: escape not confirmed or insufficient samples.')

        ax[1].set(xlabel='r (nm)',ylabel='Energy change (meV)')
        ax[1].legend(fontsize=8)
        ax[2].axhline(0,color='k',lw=0.6)
        ax[2].set(xlabel='r (nm)',ylabel='Radial force (pN)')
        ax[2].legend(fontsize=8)
        fig.suptitle(f'Rd = {rd} nm')
        fig.tight_layout()
        fig.savefig(folder/'U_fit.png',dpi=300)
        if not SHOW:
            plt.close(fig)

        pd.DataFrame(curve).to_csv(folder/'U_fit.csv',index=False)
        rows.append(record)
        print(f'Rd={rd} nm: C={C:.8g} meV, a={a:.8g} nm, w={w:.8g} nm')
        print(f'  Well depth={-ug[imin]:.8g} meV, RMSE={err:.3g} meV')
        if 'dynamic_C_meV' in record:
            print(f"  Dynamic fit: C={q[0]:.8g} meV, a={q[1]:.8g} nm, w={q[2]:.8g} nm, RMSE={de:.3g} meV")

    if rows:
        pd.DataFrame(rows).to_csv(root/'U_parameters.csv',index=False)
        print('Saved:',root/'U_parameters.csv')
        if SHOW:
            plt.show()
    else:
        raise SystemExit('No rigid.csv found.')


if __name__ == '__main__':
    main()
