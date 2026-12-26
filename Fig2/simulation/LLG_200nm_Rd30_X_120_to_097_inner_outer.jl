using MicroMagnetic, CUDA, LinearAlgebra, Printf, Dates, Statistics

set_backend("cuda")
set_precision(Float64)

# Physical parameters: same material, 200 nm square (1 nm mesh).
const Nx, Ny = 200, 200
const d, h = 1e-9, 1e-9
const Lx, Ly = Nx*d, Ny*d
const x0, y0 = Lx/2, Ly/2

const Ms, A, D, K0 = 5.8e5, 15e-12, 3.5e-3, 8e5
const Keff = K0 - mu_0*Ms^2/2
const beta, P = 0.03, 0.5
const kappa, Rd = 0.05, 30e-9
const eta, Qref = 1.84, -1.0

const all_alphas = [0.005, 0.010, 0.015, 0.020, 0.030, 0.040, 0.050]
# No arguments: run all seven cases. Optional arguments: e.g. 0.01 0.05.
const alphas = isempty(ARGS) ? reverse(copy(all_alphas)) : unique(parse.(Float64, ARGS))
@assert all(a -> a in all_alphas, alphas) "Use alpha values from all_alphas"
const ratio_test, ratio_prepare = 0.97, 1.20
const r_prepare = 25.775e-9
const block_turns = 20
const orbit_span_tol_nm = 0.02
const drift_tol_nm_turn = 5e-4
const period_rel_tol = 0.02
const match_tol_nm = 0.05
const direction_min_nm = 0.02
const record_every = 10 # 500 ps output; feedback/escape/orbit checks remain 50 ps
const log_every = 200 # 10 ns
@assert 0 < ratio_test < 1 < ratio_prepare
const alpha_ref, Jc_XY_ref = 0.01, 5.935058155e9

const dt, resc = 50e-12, 80e-9
const vtk_every = round(Int,100e-9/dt)
@assert 0 < r_prepare < resc < min(Lx,Ly)/2
const MEV = 1.602176634e-22

# Explicit upper bound used in Fig. 2(e); Jdc from the fitted potential.
const Jdc = 3.226024810659769e11
const Jdc_historical = Jc_XY_ref*sqrt(1+(alpha_ref*eta)^2)/(alpha_ref*eta)
Jref_X(alpha) = (pi/2)*alpha*eta/sqrt(1+(alpha*eta)^2)*Jdc

# Simulation time cap.
s(alpha) = (1+(alpha*eta)^2)/alpha
Tmax_ns(alpha) = ceil(Int,3500*s(alpha)/s(alpha_ref))

const out = joinpath(
    @__DIR__,
    "LLG_200nm_Rd30_X_120_to_097_inner_outer_" *
    Dates.format(now(),"yyyymmdd_HHMMSS")
)
mkdir(out) # Refuse to overwrite an existing directory.

# Mesh and pinning potential
const mesh = FDMesh(nx=Nx,ny=Ny,nz=1,dx=d,dy=d,dz=h,pbc="xy")
wrap(x,L) = mod(x+L/2,L)-L/2

const X = [wrap((i-0.5)*d-x0,Lx) for i in 1:Nx]
const Y = [wrap((j-0.5)*d-y0,Ly) for j in 1:Ny]
const dK = [-kappa*K0*exp(-(x^2+y^2)/Rd^2) for x in X,y in Y]

const phaseX = cis.(2pi.*X./Lx)
const phaseY = cis.(2pi.*Y./Ly)
const qbuf = zeros(Nx*Ny)

# Initial skyrmion
function m0(i,j,k,dx,dy,dz)
    x,y = X[i],Y[j]
    r = hypot(x,y)
    r == 0 && return (0.0,0.0,-1.0)
    theta = 2atan(exp((15e-9-r)/5e-9))
    return (-sin(theta)*x/r,-sin(theta)*y/r,cos(theta))
end

function make_sim(name)
    sim = Sim(mesh;driver="SD",name=name)
    set_Ms(sim,Ms)
    add_exch(sim,A)
    add_dmi(sim,D;type="interfacial")
    add_anis(sim,vec(Keff.+dK);axis=(0,0,1))
    return sim
end

# Position, topological charge and radius
function observe(m)
    MicroMagnetic.compute_skyrmion_number(qbuf,m,mesh)
    Q = sum(qbuf)
    R = sqrt(count(z->z<0,@view(m[3:3:end]))*d^2/pi)

    if !isfinite(Q) || abs(Q)<0.5
        return NaN,NaN,NaN,Q,R
    end

    q = reshape(qbuf,Nx,Ny)
    x = Lx/(2pi)*angle(dot(vec(sum(q,dims=2)),phaseX)/Q)
    y = Ly/(2pi)*angle(dot(vec(sum(q,dims=1)),phaseY)/Q)
    return x,y,hypot(x,y),Q,R
end

# Energy components
function energies(sim,m,t)
    MicroMagnetic.compute_system_energy(sim,sim.spin,t)
    ex = sum(sim.interactions[1].energy)
    dm = sum(sim.interactions[2].energy)
    an = sum(sim.interactions[3].energy)
    defect = d^2*h*sum(dK[i]*(1-m[3i]^2) for i in eachindex(dK))
    return (ex+dm+an,ex,dm,an,defect)./MEV
end

function initial_state()
    sim = make_sim(joinpath(out,"relax"))
    init_m0(sim,m0)
    relax(sim;max_steps=20000,stopping_dmdt=0.01,save_m_every=-1)

    m = Array(sim.spin)
    x,y,r,Q,R = observe(m)
    @assert isfinite(r) && r<1e-9 && abs(Q-Qref)<0.2 && R>0 "Invalid initial state"
    @printf("Initial: Q=%.6f, R=%.3f nm, r=%.3f nm\n",Q,R*1e9,r*1e9)

    save_ovf(sim,joinpath(out,"relaxed"))
    save_vtk(sim,joinpath(out,"relaxed"))

    open(joinpath(out,"parameters.txt"),"w") do io
        for (k,v) in pairs((;
            Nx,Ny,d,h,x0,y0,Ms,A,D,K0,Keff,
            beta,P,kappa,Rd,eta,Qref,
            alphas,ratio_test,ratio_prepare,r_prepare,alpha_ref,Jc_XY_ref,Jdc,Jdc_historical,dt,resc,vtk_every,record_every,log_every,
            block_turns,orbit_span_tol_nm,drift_tol_nm_turn,period_rel_tol,match_tol_nm,direction_min_nm
        ))
            println(io,"$k = $v")
        end
        println(io,"pbc = xy")
        println(io,"temperature = 0 K")
        println(io,"explicit_demag = false")
        println(io,"MicroMagnetic = $(pkgversion(MicroMagnetic))")
        println(io,"Jdc source: fitted potential")
        println(io,"Jdc_historical: historical normalization")
        println(io,"Jref_X(alpha) = (pi/2)*alpha*eta/sqrt(1+(alpha*eta)^2)*Jdc")
        println(io,"Jref_X is a theoretical upper bound, not an exact critical current")
        println(io,"J0 = ratio_prepare*Jref_X(alpha) in preparation; ratio_test*Jref_X(alpha) in both tests")
        println(io,"200 nm film uses the 240 nm reference-current calibration")
        println(io,"Prepare outer branch until first sampled r >= 25.775 nm, then continue the same magnetization at 0.97")
        println(io,"Jx = -J0*sign(x+beta*eta*y), Jy = 0 (Qref = -1)")
        println(io,"At the switching line, Jx = +J0")
        println(io,"Only centered initial state forces (+J0,0); outer test uses position-dependent sign")
        println(io,"Jx,Jy,Jabs: current during preceding interval")
        println(io,"Integrator time is local to each feedback interval")
        println(io,"tau_ns = alpha*t_ns/(1+(alpha*eta)^2)")
        println(io,"Tmax uses the XY time budget; no exact X time scaling is assumed")
        println(io,"Convergence diagnostics: last 41 section crossings, span <= 0.02 nm, each 20-turn net drift <= 5e-4 nm/turn, relative period span <= 0.02")
        println(io,"time_limit alone does not establish pinning; orbit_converged is a finite-time diagnostic")
        println(io,"Early stop only after section convergence and observed net approach from requested side; compare both section radius and period")
    end
    return m
end

# Section diagnostics: 41 crossings = two consecutive 20-turn windows.
function metrics(rr,tt,expected_sign)
    n = length(rr)
    if n < 2*block_turns+1
        return (converged=false,rmean=NaN,span=NaN,drift=NaN,period=NaN,
                period_rel_span=NaN,approach=NaN,direction_ok=false)
    end
    r = rr[end-2*block_turns:end]
    t = tt[end-2*block_turns:end]
    periods = diff(t)
    span(v) = maximum(v)-minimum(v)
    pmean = mean(periods)
    dr = max(abs(r[block_turns+1]-r[1]),abs(r[end]-r[block_turns+1]))/block_turns
    pspan = pmean>0 ? span(periods)/pmean : Inf
    rmean = mean(r)
    # First crossing vs the settled section, not instantaneous radius at arbitrary phase.
    approach = expected_sign*(rmean-rr[1])
    direction_ok = approach >= direction_min_nm
    return (converged=span(r)<=orbit_span_tol_nm && dr<=drift_tol_nm_turn && pspan<=period_rel_tol,
            rmean=rmean,span=span(r),drift=dr,period=pmean,
            period_rel_span=pspan,approach=approach,direction_ok=direction_ok)
end

function make_llg(dir,alpha,J0)
    sim = make_sim(joinpath(dir,"llg"))
    set_driver(sim;driver="LLG",alpha=alpha)
    jx = Ref(J0)
    add_stt(sim;model=:zhang_li,Ms=Ms,P=P,xi=beta,
            J=(1e12,0.0,0.0),ft=t->jx[]/1e12,name="stt_x")
    return sim,jx
end

function run_phase!(sim,m,jx,alpha,J0,dir,phase,Q0,E0;expected_sign=0)
    preparing = phase==:prepare
    mkdir(dir)
    vtkdir = joinpath(dir,"vtk")
    mkdir(vtkdir)
    Tmax = Tmax_ns(alpha)
    tau_factor = 1/s(alpha)
    MicroMagnetic.reset_integrator!(sim.driver.integrator)
    init_m0(sim,m;norm=false)
    x,y,r,Q,R = observe(m)
    rstart,rmax,rmin = r,r,r
    t = 0.0
    status = "time_limit"
    rr,tt = Float64[],Float64[]
    E = energies(sim,m,0.0)
    save_vtk(sim,joinpath(vtkdir,"m_000000000ps"))
    save_ovf(sim,joinpath(dir,"initial"))

    open(joinpath(dir,"trajectory.csv"),"w") do io
        open(joinpath(dir,"turns.csv"),"w") do turns
            println(io,"t_ns,Jx_A_m2,Jy_A_m2,Jabs_A_m2,x_nm,y_nm,r_nm,vx_m_s,vy_m_s,v_m_s,Q,R_nm,Etotal_meV,Eex_meV,Edmi_meV,Eanis_meV,Edef_meV,V_meV,dEdef_meV,dEhom_meV,tau_ns")
            println(io,join((0.0,NaN,NaN,NaN,x*1e9,y*1e9,r*1e9,0.0,0.0,0.0,Q,R*1e9,
                E...,E[1]-E0[1],E[5]-E0[5],(E[1]-E0[1])-(E[5]-E0[5]),0.0),','))
            println(turns,"turn,t_ns,r_nm,dr_nm,vr_m_s,period_ns")
            flush(io); flush(turns)
            nmax = round(Int,Tmax*1e-9/dt)
            for n in 1:nmax
                # Use current position in BOTH phases, including first step of outer test.
                jx[] = ((n==1 && (preparing || expected_sign==1)) || r<1e-15 || x+beta*eta*y<=0) ? J0 : -J0
                MicroMagnetic.reset_integrator!(sim.driver.integrator)
                init_m0(sim,m;norm=false)
                run_until(sim,dt;save_data=false)
                if !sim.driver.integrator.succeed || sim.driver.integrator.t<dt-1e-15
                    status = "integration_failed"
                    break
                end
                t = n*dt
                copyto!(m,sim.spin)
                xo,yo,ro = x,y,r
                x,y,r,Q,R = observe(m)
                valid = isfinite(r) && isfinite(Q) && abs(Q-Q0)<=0.2 && isfinite(R) && R>0
                if valid
                    rmax = max(rmax,r); rmin = min(rmin,r)
                end
                stop_now = false
                if !valid
                    status = "topology_changed"; stop_now = true
                elseif r>=resc
                    status = "escaped"; stop_now = true
                elseif preparing && r>=r_prepare
                    status = "target_reached"; stop_now = true
                elseif !preparing && yo>=0 && y<0
                    f = yo/(yo-y)
                    xc = xo+f*wrap(x-xo,Lx)
                    if xc>1e-9
                        tc = (n-1+f)*dt*1e9
                        rc = xc*1e9 # at y=0, r=x>0
                        dr = isempty(rr) ? NaN : rc-rr[end]
                        period = isempty(tt) ? NaN : tc-tt[end]
                        push!(rr,rc); push!(tt,tc)
                        println(turns,join((length(rr),tc,rc,dr,dr/period,period),','))
                        flush(turns)
                        met = metrics(rr,tt,expected_sign)
                        if met.converged && met.direction_ok
                            status = "orbit_converged"; stop_now = true
                        end
                    end
                end
                log_now = n==1 || n%log_every==0 || stop_now || n==nmax
                if n%record_every==0 || log_now
                    E = energies(sim,m,dt)
                    V = E[1]-E0[1]; dp = E[5]-E0[5]
                    vx = wrap(x-xo,Lx)/dt; vy = wrap(y-yo,Ly)/dt
                    println(io,join((t*1e9,jx[],0.0,abs(jx[]),x*1e9,y*1e9,r*1e9,vx,vy,hypot(vx,vy),Q,R*1e9,
                        E...,V,dp,V-dp,t*1e9*tau_factor),','))
                    if log_now
                        @printf("[%s] t=%.3f ns, Jx=%+.3e, r=%.6f nm, Q=%.6f, turns=%d\n",string(phase),t*1e9,jx[],r*1e9,Q,length(rr))
                        flush(io)
                    end
                end
                if n%vtk_every==0 && valid
                    save_vtk(sim,joinpath(vtkdir,@sprintf("m_%09dps",round(Int,t*1e12))))
                end
                stop_now && break
            end
        end
    end
    if status!="integration_failed"
        save_vtk(sim,joinpath(vtkdir,"final"))
        save_ovf(sim,joinpath(dir,"final"))
    end
    met = metrics(rr,tt,expected_sign)
    @printf("[%s] %s: t=%.3f ns, rstart=%.6f nm, rend=%.6f nm, turns=%d\n",
        string(phase),status,t*1e9,rstart*1e9,r*1e9,length(rr))
    return (status=status,t_ns=t*1e9,rstart_nm=rstart*1e9,rend_nm=r*1e9,
            rmin_nm=rmin*1e9,rmax_nm=rmax*1e9,Q=Q,nturns=length(rr),met=met)
end

function run_branch(mstart,alpha,branch)
    Jref = Jref_X(alpha)
    Jtest,Jprep = ratio_test*Jref,ratio_prepare*Jref
    dir = joinpath(out,@sprintf("alpha_%.3f",alpha),string(branch))
    mkpath(dir)
    m = copy(mstart)
    sim,jx = make_llg(dir,alpha,branch==:outer ? Jprep : Jtest)
    init_m0(sim,m;norm=false)
    x,y,r,Q0,R = observe(m)
    E0 = energies(sim,m,0.0)
    prep_status = "not_required"
    prep_t_ns,switch_r_nm = 0.0,NaN
    @printf("\n===== alpha=%.3f %s, JUB=%.9e, Jprep=%.9e, Jtest=%.9e =====\n",alpha,string(branch),Jref,Jprep,Jtest)
    if branch==:outer
        prep = run_phase!(sim,m,jx,alpha,Jprep,joinpath(dir,"prepare"),:prepare,Q0,E0)
        prep_status,prep_t_ns,switch_r_nm = prep.status,prep.t_ns,prep.rend_nm
        if prep_status!="target_reached"
            return (branch=branch,prep_status=prep_status,prep_t_ns=prep_t_ns,switch_r_nm=switch_r_nm,test=nothing)
        end
        @printf("Switch 1.20 -> 0.97: r=%.6f nm, t=%.3f ns\n",switch_r_nm,prep_t_ns)
    end
    # m was updated in place by the preparation phase. No relaxation or new texture.
    z = run_phase!(sim,m,jx,alpha,Jtest,joinpath(dir,"test"),:test,Q0,E0;expected_sign=branch==:inner ? 1 : -1)
    return (branch=branch,prep_status=prep_status,prep_t_ns=prep_t_ns,switch_r_nm=switch_r_nm,test=z)
end

function branch_row(alpha,b)
    j = Jref_X(alpha)
    prefix = (alpha,string(b.branch),j,ratio_test*j,ratio_prepare*j,Tmax_ns(alpha),b.prep_status,b.prep_t_ns,b.switch_r_nm)
    z = b.test
    isnothing(z) && return (prefix...,"not_started",ntuple(_->NaN,15)...)
    m = z.met
    return (prefix...,z.status,z.t_ns,z.rstart_nm,z.rend_nm,z.rmin_nm,z.rmax_nm,z.Q,z.nturns,
            m.converged,m.rmean,m.span,m.drift,m.period,m.period_rel_span,m.approach,m.direction_ok)
end

function compare_branches(i,o)
    a,b = i.test,o.test
    if isnothing(a) || isnothing(b)
        verdict = (!isnothing(a) && a.status=="escaped") ? "escape_observed" : "preparation_incomplete"
        return (verdict,NaN,NaN,NaN,NaN)
    end
    ma,mb = a.met,b.met
    dr = abs(ma.rmean-mb.rmean)
    pmean = (ma.period+mb.period)/2
    dp = pmean>0 ? abs(ma.period-mb.period)/pmean : NaN
    verdict = if a.status=="escaped" || b.status=="escaped"
        "escape_observed"
    elseif a.status=="integration_failed" || b.status=="integration_failed"
        "integration_failed"
    elseif a.status=="topology_changed" || b.status=="topology_changed"
        "topology_changed"
    elseif a.status=="orbit_converged" && b.status=="orbit_converged" && dr<=match_tol_nm && dp<=period_rel_tol && a.rstart_nm < (ma.rmean+mb.rmean)/2 < b.rstart_nm
        "matched_pinned_orbit"
    else
        "inconclusive"
    end
    return (verdict,ma.rmean,mb.rmean,dr,dp)
end

function main()
    println("Output: ",out)
    mstart = initial_state()
    open(joinpath(out,"summary_branches.csv"),"w") do io
        open(joinpath(out,"summary_pairs.csv"),"w") do pairs
            println(io,"alpha,branch,JUB_A_m2,Jtest_A_m2,Jprep_A_m2,Tmax_ns,prep_status,prep_t_ns,switch_r_nm,status,t_ns,rstart_nm,rend_nm,rmin_nm,rmax_nm,Q,nturns,converged,section_rmean_nm,section_span_nm,drift_nm_turn,period_ns,period_rel_span,approach_nm,direction_ok")
            println(pairs,"alpha,JUB_A_m2,Jtest_A_m2,Jprep_A_m2,verdict,section_inner_nm,section_outer_nm,section_diff_nm,period_rel_diff")
            flush(io); flush(pairs)
            for alpha in alphas
                i = run_branch(mstart,alpha,:inner)
                println(io,join(branch_row(alpha,i),',')); flush(io)
                o = run_branch(mstart,alpha,:outer)
                println(io,join(branch_row(alpha,o),',')); flush(io)
                j = Jref_X(alpha)
                c = compare_branches(i,o)
                println(pairs,join((alpha,j,ratio_test*j,ratio_prepare*j,c...),',')); flush(pairs)
                @printf("alpha=%.3f pair verdict: %s, section difference %.6g nm\n",alpha,c[1],c[4])
            end
        end
    end
    println("Saved in: ",out)
end
main()
