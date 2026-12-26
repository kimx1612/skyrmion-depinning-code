using MicroMagnetic, CUDA, LinearAlgebra, Printf, Dates, Statistics

set_backend("cuda")
set_precision(Float64)

# Only the lateral system size and defect center change.
const Nx, Ny = 200, 200
const d, h = 1e-9, 1e-9
const Lx, Ly = Nx*d, Ny*d
const x0, y0 = Lx/2, Ly/2
const Ms, A, D, K0 = 5.8e5, 15e-12, 3.5e-3, 8e5
const Keff = K0 - mu_0*Ms^2/2
const beta, P = 0.03, 0.5
const kappa, Rd = 0.05, 30e-9
const eta, Qref = 1.84, -1.0
const alphas = [0.005, 0.010, 0.015, 0.020, 0.030, 0.040, 0.050]
const ratio_test, ratio_prepare = 0.97, 1.03
const alpha_ref, Jc_ref = 0.01, 5.935058155e9
const dt, resc = 50e-12, 80e-9
const vtk_every = round(Int, 100e-9/dt)
const record_every = 10  # 500 ps; set to 1 for the old 50 ps output
const log_every = 200    # 10 ns; feedback and orbit checks still every 50 ps
const MEV = 1.602176634e-22
const r_prepare_nm = 25.775
const r_prepare = r_prepare_nm*1e-9

# Numerical criteria: unchanged.
const block_turns = 20
const orbit_span_tol_nm = 0.02
const drift_tol_nm_turn = 5e-4
const match_tol_nm = 0.05
const skip_crossings = 2
const direction_turns = 5
const direction_min_nm = 0.02
const direction_fraction = 0.8
const period_rel_tol = 0.02

@assert 0 < r_prepare < resc < min(Lx,Ly)/2
@assert 0 < ratio_test < 1 < ratio_prepare

# Reference-current calibration: 240 nm film.
g(alpha) = alpha*eta/sqrt(1+(alpha*eta)^2)
Jc(alpha) = Jc_ref*g(alpha)/g(alpha_ref)
s(alpha) = (1+(alpha*eta)^2)/alpha
Tmax_ns(alpha) = ceil(Int,3500*s(alpha)/s(alpha_ref))

# Read the old directory, never write to it. Use a separate 200 nm directory.
const oldout = abspath(get(ENV, "LLG_XY_RESUME_DIR", joinpath(@__DIR__,
    "LLG_240nm_Rd30_XY_subcritical_inner_outer_097_20261210_153310")))
const out = abspath(get(ENV, "LLG_XY_200_DIR", joinpath(dirname(oldout),
    "LLG_200nm_Rd30_XY_subcritical_inner_outer_097")))

# Explicitly preserve previous results and the currently running 0.010 point.
# Only 0.015 and 0.020 are candidates by default; existing complete or partial
# directories at either size are also protected against automatic overwriting.
const protected_alphas = Set([0.005, 0.030, 0.040, 0.050])
const keep_running_240 = Set([0.010])

# ---------------- Mesh and initial state ----------------
const mesh = FDMesh(nx=Nx, ny=Ny, nz=1, dx=d, dy=d, dz=h, pbc="xy")
wrap(x,L) = mod(x+L/2,L)-L/2
const X = [wrap((i-0.5)*d-x0,Lx) for i in 1:Nx]
const Y = [wrap((j-0.5)*d-y0,Ly) for j in 1:Ny]
const dK = [-kappa*K0*exp(-(x^2+y^2)/Rd^2) for x in X, y in Y]
const phaseX = cis.(2pi.*X./Lx)
const phaseY = cis.(2pi.*Y./Ly)
const qbuf = zeros(Nx*Ny)

function m0(i,j,k,dx,dy,dz)
    x,y = X[i],Y[j]
    r = hypot(x,y)
    r == 0 && return (0.0,0.0,-1.0)
    theta = 2atan(exp((15e-9-r)/5e-9))
    return (-sin(theta)*x/r, -sin(theta)*y/r, cos(theta))
end

function make_sim(name)
    sim = Sim(mesh;driver="SD",name=name)
    set_Ms(sim,Ms)
    add_exch(sim,A)
    add_dmi(sim,D;type="interfacial")
    add_anis(sim,vec(Keff.+dK);axis=(0,0,1))
    return sim
end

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

function energies(sim,m,t)
    MicroMagnetic.compute_system_energy(sim,sim.spin,t)
    ex = sum(sim.interactions[1].energy)
    dm = sum(sim.interactions[2].energy)
    an = sum(sim.interactions[3].energy)
    defect = d^2*h*sum(dK[i]*(1-m[3i]^2) for i in eachindex(dK))
    return (ex+dm+an,ex,dm,an,defect)./MEV
end

function initial_state(initdir)
    sim = make_sim(joinpath(initdir,"relax"))
    init_m0(sim,m0)
    relax(sim;max_steps=20000,stopping_dmdt=0.01,save_m_every=-1)
    m = Array(sim.spin)
    x,y,r,Q,R = observe(m)
    @assert isfinite(r) && r<1e-9 && abs(Q-Qref)<0.2 && R>0 "Invalid initial state"
    @printf("Initial: Q=%.6f, R=%.3f nm, r=%.6f nm\n",Q,R*1e9,r*1e9)
    E0 = energies(sim,m,0.0)
    save_ovf(sim,joinpath(initdir,"relaxed"))
    save_vtk(sim,joinpath(initdir,"relaxed"))
    open(joinpath(initdir,"parameters.txt"),"w") do io
        for (k,v) in pairs((; Nx,Ny,d,h,x0,y0,Ms,A,D,K0,Keff,beta,P,kappa,Rd,
            eta,Qref,alphas,ratio_test,ratio_prepare,alpha_ref,Jc_ref,dt,resc,
            vtk_every,record_every,log_every,r_prepare_nm,block_turns,orbit_span_tol_nm,drift_tol_nm_turn,
            match_tol_nm,skip_crossings,direction_turns,direction_min_nm,
            direction_fraction,period_rel_tol))
            println(io,"$k = $v")
        end
        println(io,"pbc = xy; temperature = 0 K; explicit_demag = false")
        println(io,"MicroMagnetic = $(pkgversion(MicroMagnetic))")
        println(io,"Jc(alpha) = Jc_ref*g(alpha)/g(alpha_ref)")
        println(io,"g(alpha) = alpha*eta/sqrt(1+(alpha*eta)^2)")
        println(io,"Reference-current calibration: 240 nm film.")
        println(io,"Tmax_ns is a computational cap for EACH phase, not a pinning criterion")
        println(io,"Outer preparation target radius.")
        println(io,"feedback: a=Qref^2+alpha*beta*eta^2; b=Qref*(alpha-beta)*eta")
        println(io,"Jx=-J0*(a*x+b*y)/(hypot(a,b)*r)")
        println(io,"Jy=-J0*(a*y-b*x)/(hypot(a,b)*r)")
        println(io,"Feedback and orbit checks every dt; energies and trajectory rows every record_every steps, plus first and terminal steps.")
        println(io,"All trajectories use phase-local time. First row current = NaN (no preceding interval).")
        println(io,"Outer test t=0 is the actual final preparation state; no relaxation or reset of magnetization at switching.")
        println(io,"Poincare section: +x axis, crossing direction locked to first valid crossing; r_cross=x_cross.")
        println(io,"Energy changes reference common relaxed state; velocities reference preceding interval.")
        println(io,"Pinning assessment uses matched inner and outer periodic orbits.")
    end
    return m,Q,E0
end

# ---------------- Numerical diagnostics: unchanged ----------------
function orbit_metrics(rs,ts)
    n = length(rs)
    if n == 0
        return (rmean=NaN,span=NaN,drift=NaN,period=NaN,period_rel_span=NaN,stable=false)
    end
    k = min(n,block_turns+1)
    tail = @view rs[n-k+1:n]
    span = maximum(tail)-minimum(tail)
    drift = k>1 ? (tail[end]-tail[1])/(k-1) : NaN
    period = k>1 ? (ts[end]-ts[n-k+1])/(k-1) : NaN
    period_rel_span = NaN
    stable = false
    if n >= 2*block_turns+1
        i = n-2*block_turns
        j = n-block_turns
        w = @view rs[i:n]
        span = maximum(w)-minimum(w)
        d1 = (rs[j]-rs[i])/block_turns
        d2 = (rs[n]-rs[j])/block_turns
        periods = diff(@view ts[i:n])
        pmean = mean(periods)
        period_rel_span = pmean>0 ? (maximum(periods)-minimum(periods))/pmean : Inf
        stable = span <= orbit_span_tol_nm &&
            abs(d1)<=drift_tol_nm_turn && abs(d2)<=drift_tol_nm_turn &&
            period_rel_span<=period_rel_tol
    end
    return (rmean=mean(tail),span=span,drift=drift,period=period,
        period_rel_span=period_rel_span,stable=stable)
end

function direction_metrics(rs,expected_sign)
    first = skip_crossings+1
    last_start = length(rs)-direction_turns
    best = NaN
    ok = false
    for i in first:last_start
        dr = expected_sign .* diff(@view rs[i:i+direction_turns])
        progress = sum(dr)
        best = isnan(best) ? progress : max(best,progress)
        if progress >= direction_min_nm &&
            count(v->v>0,dr) >= ceil(Int,direction_fraction*direction_turns)
            ok = true
        end
    end
    return (ok=ok,best=best)
end

# ---------------- Simulation and feedback: unchanged ----------------
function make_llg(dir,alpha,J0)
    sim = make_sim(joinpath(dir,"llg"))
    set_driver(sim;driver="LLG",alpha=alpha)
    jx,jy = Ref(J0),Ref(0.0)
    add_stt(sim;model=:zhang_li,Ms=Ms,P=P,xi=beta,
        J=(1e12,0.0,0.0),ft=t->jx[]/1e12,name="stt_x")
    add_stt(sim;model=:zhang_li,Ms=Ms,P=P,xi=beta,
        J=(0.0,1e12,0.0),ft=t->jy[]/1e12,name="stt_y")
    return sim,jx,jy
end

function run_phase!(sim,m,jx,jy,alpha,J0,dir,phase,Q0,E0;
                    expected_sign=0)
    preparing = phase==:prepare
    Tmax = Tmax_ns(alpha)
    a = Qref^2 + alpha*beta*eta^2
    b = Qref*(alpha-beta)*eta
    ab = hypot(a,b)
    tau_factor = 1/s(alpha)

    ispath(dir) && error("Phase directory already exists: $dir")
    mkpath(dir)
    vtkdir = joinpath(dir,"vtk")
    mkpath(vtkdir)
    MicroMagnetic.reset_integrator!(sim.driver.integrator)
    init_m0(sim,m;norm=false)

    x,y,r,Q,R = observe(m)
    rstart = r
    rmax,rmin = r,r
    t = 0.0
    rs,ts = Float64[],Float64[]
    rotation = 0
    angle_sum = 0.0
    last_cross_angle = NaN
    status = "time_limit"
    E = energies(sim,m,0.0)
    save_vtk(sim,joinpath(vtkdir,"m_000000000ps"))

    open(joinpath(dir,"trajectory.csv"),"w") do io
        open(joinpath(dir,"turns.csv"),"w") do turns
            println(io,"t_ns,Jx_A_m2,Jy_A_m2,Jabs_A_m2,x_nm,y_nm,r_nm,vx_m_s,vy_m_s,v_m_s,Q,R_nm,Etotal_meV,Eex_meV,Edmi_meV,Eanis_meV,Edef_meV,V_meV,dEdef_meV,dEhom_meV,tau_ns")
            println(io,join((0.0,NaN,NaN,NaN,x*1e9,y*1e9,r*1e9,
                0.0,0.0,0.0,Q,R*1e9,E...,E[1]-E0[1],E[5]-E0[5],
                (E[1]-E0[1])-(E[5]-E0[5]),0.0),','))
            println(turns,"turn,t_ns,r_nm,dr_nm,vr_m_s,period_ns,rotation_sign")
            flush(io)
            flush(turns)

            nsteps = round(Int,Tmax*1e-9/dt)
            for n in 1:nsteps
                if r<1e-15 || (n==1 && r<1e-9)
                    jx[],jy[] = J0,0.0
                else
                    jx[] = -J0*(a*x+b*y)/(ab*r)
                    jy[] = -J0*(a*y-b*x)/(ab*r)
                end
                @assert isapprox(hypot(jx[],jy[]),J0;rtol=1e-12) "Current magnitude mismatch"

                MicroMagnetic.reset_integrator!(sim.driver.integrator)
                init_m0(sim,m;norm=false)
                run_until(sim,dt;save_data=false)
                if !sim.driver.integrator.succeed || sim.driver.integrator.t<dt-1e-15
                    status = "integration_failed"
                    break
                end

                t = n*dt
                copyto!(m,sim.spin)
                xold,yold = x,y
                x,y,r,Q,R = observe(m)
                vx = wrap(x-xold,Lx)/dt
                vy = wrap(y-yold,Ly)/dt
                # State and Poincare diagnostics are evaluated every dt.
                # Only energy computation / trajectory output is decimated.
                stop_now = false
                if !isfinite(r) || !isfinite(Q) || abs(Q-Q0)>0.2 || R==0
                    status = "topology_changed"
                    stop_now = true
                else
                    rmax,rmin = max(rmax,r),min(rmin,r)
                    if r>=resc
                        status = "escaped"
                        stop_now = true
                    elseif preparing && r>=r_prepare
                        status = "target_reached"
                        stop_now = true
                    else
                        dphi = atan(xold*y-yold*x,xold*x+yold*y)
                        angle_sum += dphi
                        crosssign = yold>=0 && y<0 ? -1 : (yold<=0 && y>0 ? 1 : 0)
                        if crosssign != 0 && (rotation==0 || crosssign==rotation)
                            f = yold/(yold-y)
                            xc = xold+f*(x-xold)
                            cross_angle = angle_sum-dphi+atan(-yold*xc,xold*xc)
                            full_turn = rotation==0 || rotation*(cross_angle-last_cross_angle)>pi
                            if xc>1e-9 && full_turn
                                last_cross_angle = cross_angle
                                tc = (n-1+f)*dt*1e9
                                rc = xc*1e9
                                if rotation==0
                                    rotation = crosssign
                                end
                                dr = isempty(rs) ? NaN : rc-rs[end]
                                period = isempty(ts) ? NaN : tc-ts[end]
                                vr = dr/period
                                push!(rs,rc)
                                push!(ts,tc)
                                println(turns,join((length(rs),tc,rc,dr,vr,period,rotation),','))
                                flush(turns)
                                if length(rs)>1
                                    @printf("[%s] Turn %d: t=%.4f ns, r=%.6f nm, dr=%+.6f nm\n",
                                        string(phase),length(rs),tc,rc,dr)
                                end
                                if !preparing && orbit_metrics(rs,ts).stable
                                    status = "orbit_converged"
                                    stop_now = true
                                end
                            end
                        end
                    end
                end

                log_now = n==1 || n%log_every==0 || stop_now || n==nsteps
                if n==1 || n%record_every==0 || log_now || n==nsteps
                    E = energies(sim,m,dt)
                    V = E[1]-E0[1]
                    dp = E[5]-E0[5]
                    println(io,join((t*1e9,jx[],jy[],hypot(jx[],jy[]),
                        x*1e9,y*1e9,r*1e9,vx,vy,hypot(vx,vy),Q,R*1e9,
                        E...,V,dp,V-dp,t*1e9*tau_factor),','))
                    if log_now
                        @printf("[%s] t=%.3f ns, r=%.6f nm, Q=%.6f, V=%.4f meV\n",
                            string(phase),t*1e9,r*1e9,Q,V)
                        flush(io)
                    end
                end
                if n%vtk_every==0 && isfinite(r)
                    save_vtk(sim,joinpath(vtkdir,@sprintf("m_%09dps",round(Int,t*1e12))))
                end
                stop_now && break
            end
        end
    end

    if status != "integration_failed"
        save_vtk(sim,joinpath(vtkdir,"final"))
        save_ovf(sim,joinpath(dir,"final"))
    end
    met = orbit_metrics(rs,ts)
    dm = expected_sign==0 ? (ok=false,best=NaN) : direction_metrics(rs,expected_sign)
    @printf("[%s] %s: t=%.3f ns, start=%.6f nm, end=%.6f nm, turns=%d\n",
        string(phase),status,t*1e9,rstart*1e9,r*1e9,length(rs))
    return (status=status,t_ns=t*1e9,rstart_nm=rstart*1e9,rend_nm=r*1e9,
        rmin_nm=rmin*1e9,rmax_nm=rmax*1e9,Q=Q,ncross=length(rs),
        rotation=rotation,rmean_nm=met.rmean,span_nm=met.span,
        drift_nm_turn=met.drift,period_ns=met.period,
        period_rel_span=met.period_rel_span,direction_ok=dm.ok,
        direction_progress_nm=dm.best)
end

# ---------------- Independent inner / outer branches ----------------
function run_branch(mstart,alpha,branch,Q0,E0)
    Jcrit = Jc(alpha)
    Jtest = ratio_test*Jcrit
    Jprep = ratio_prepare*Jcrit
    adir = joinpath(out,@sprintf("alpha_%.3f",alpha),string(branch))
    ispath(adir) && error("Branch directory already exists: $adir")
    mkpath(adir)
    m = copy(mstart)
    sim,jx,jy = make_llg(adir,alpha,branch==:outer ? Jprep : Jtest)
    prep_status = "not_required"
    prep_t_ns = 0.0
    switch_r_nm = NaN

    @printf("\n===== alpha=%.3f, %s, Jc=%.9e, Jtest=%.9e, Jprep=%.9e =====\n",
        alpha,string(branch),Jcrit,Jtest,Jprep)
    if branch==:outer
        prep = run_phase!(sim,m,jx,jy,alpha,Jprep,joinpath(adir,"prepare"),:prepare,Q0,E0)
        prep_status,prep_t_ns,switch_r_nm = prep.status,prep.t_ns,prep.rend_nm
        if prep.status != "target_reached"
            @printf("Outer test not started: preparation %s\n",prep.status)
            return (branch=branch,prep_status=prep_status,prep_t_ns=prep_t_ns,
                switch_r_nm=switch_r_nm,test=nothing)
        end
        @printf("Switch 1.03 -> 0.97 Jc: r=%.6f nm, t_prepare=%.3f ns\n",
            switch_r_nm,prep_t_ns)
    end
    test = run_phase!(sim,m,jx,jy,alpha,Jtest,joinpath(adir,"test"),:test,Q0,E0;
        expected_sign=branch==:inner ? 1 : -1)
    return (branch=branch,prep_status=prep_status,prep_t_ns=prep_t_ns,
        switch_r_nm=switch_r_nm,test=test)
end

function branch_row(alpha,b)
    prefix = (alpha,string(b.branch),Jc(alpha),ratio_test*Jc(alpha),
        ratio_prepare*Jc(alpha),Tmax_ns(alpha),b.prep_status,b.prep_t_ns,b.switch_r_nm)
    z = b.test
    if isnothing(z)
        return (prefix...,"not_started",ntuple(_->NaN,15)...)
    end
    return (prefix...,z.status,z.t_ns,z.rstart_nm,z.rend_nm,z.rmin_nm,z.rmax_nm,z.Q,
        z.ncross,z.rotation,z.rmean_nm,z.span_nm,z.drift_nm_turn,z.period_ns,
        z.period_rel_span,z.direction_ok,z.direction_progress_nm)
end

function compare_branches(inner,outer)
    i,o = inner.test,outer.test
    if isnothing(i) || isnothing(o)
        verdict = !isnothing(i) && i.status=="escaped" ? "escape_observed" : "preparation_incomplete"
        return (verdict=verdict,rinner=isnothing(i) ? NaN : i.rmean_nm,
            router=isnothing(o) ? NaN : o.rmean_nm,
            diff=NaN,period_rel_diff=NaN,
            rin=isnothing(i) ? NaN : i.rstart_nm,
            rout=isnothing(o) ? NaN : o.rstart_nm,
            dirin=!isnothing(i) && i.direction_ok,dirout=!isnothing(o) && o.direction_ok)
    end
    dr = abs(i.rmean_nm-o.rmean_nm)
    pmean = (i.period_ns+o.period_ns)/2
    pdiff = isfinite(pmean) && pmean>0 ? abs(i.period_ns-o.period_ns)/pmean : NaN
    rmid = (i.rmean_nm+o.rmean_nm)/2
    straddle = i.rstart_nm < rmid < o.rstart_nm
    same_rotation = i.rotation != 0 && i.rotation==o.rotation
    verdict = if i.status=="escaped" || o.status=="escaped"
        "escape_observed"
    elseif i.status=="integration_failed" || o.status=="integration_failed"
        "integration_failed"
    elseif i.status=="topology_changed" || o.status=="topology_changed"
        "topology_changed"
    elseif i.status=="orbit_converged" && o.status=="orbit_converged" &&
        i.direction_ok && o.direction_ok && straddle && same_rotation &&
        dr<=match_tol_nm && pdiff<=period_rel_tol
        "attractor_supported"
    else
        "inconclusive"
    end
    return (verdict=verdict,rinner=i.rmean_nm,router=o.rmean_nm,diff=dr,
        period_rel_diff=pdiff,rin=i.rstart_nm,rout=o.rstart_nm,
        dirin=i.direction_ok,dirout=o.direction_ok)
end

# ---------------- Read-only old scan / separate new summaries ----------------
const branch_header = "alpha,branch,Jc_A_m2,Jtest_A_m2,Jprepare_A_m2,Tmax_per_phase_ns,prepare_status,prepare_t_ns,switch_r_nm,test_status,test_t_ns,r_start_nm,r_final_nm,rmin_nm,rmax_nm,Q_final,n_crossings,rotation_sign,r_tail_mean_nm,tail_span_nm,tail_drift_nm_turn,period_ns,period_rel_span,direction_ok,direction_progress_nm"
const pair_header = "alpha,J_over_Jc,Jc_A_m2,Jtest_A_m2,verdict,r_inner_mean_nm,r_outer_mean_nm,delta_r_nm,period_rel_diff,r_inner_start_nm,r_outer_start_nm,inner_outward_evidence,outer_inward_evidence"

function read_summary(path,header)
    isfile(path) || error("Missing existing summary: $path")
    lines = filter(line->!isempty(strip(line)),readlines(path))
    !isempty(lines) && strip(lines[1])==header || error("Unexpected CSV header: $path")
    ncol = length(split(header,','))
    rows = String.(lines[2:end])
    for row in rows
        length(split(row,','))==ncol || error("Incomplete CSV row in $path: $row")
    end
    return rows
end

row_alpha(row) = parse(Float64,first(split(row,',')))

function check_parameters(dir; nx=Nx, ny=Ny, xc=x0, yc=y0)
    path = joinpath(dir,"parameters.txt")
    isfile(path) || error("Missing parameters.txt: $path")
    pars = Dict{String,String}()
    for line in readlines(path)
        z = split(line," = ";limit=2)
        length(z)==2 && (pars[strip(z[1])] = strip(z[2]))
    end
    for (k,v) in pairs((; Nx=nx,Ny=ny,d,h,x0=xc,y0=yc,Ms,A,D,K0,Keff,beta,P,kappa,Rd,
        eta,Qref,ratio_test,ratio_prepare,alpha_ref,Jc_ref,dt,resc,
        vtk_every,r_prepare_nm,block_turns,orbit_span_tol_nm,drift_tol_nm_turn,
        match_tol_nm,skip_crossings,direction_turns,direction_min_nm,
        direction_fraction,period_rel_tol))
        key = string(k)
        haskey(pars,key) || error("Parameters missing $key in $path")
        old = tryparse(Float64,pars[key])
        old !== nothing && isapprox(old,Float64(v);rtol=1e-12,atol=0.0) ||
            error("Parameter mismatch in $path: $key: old=$(pars[key]), expected=$v")
    end
    old_version = get(pars,"MicroMagnetic", "unknown")
    if old_version != string(pkgversion(MicroMagnetic))
        @warn "MicroMagnetic version differs from saved scan" dir old_version new_version=string(pkgversion(MicroMagnetic))
    end
end

function check_summary_rows(pair_rows,branch_rows)
    seen = Set{Float64}()
    for row in pair_rows
        z = split(row,',')
        alpha = parse(Float64,z[1])
        alpha in alphas || error("Unexpected alpha in existing summary: $alpha")
        alpha in seen && error("Duplicate pair row for alpha=$alpha")
        push!(seen,alpha)
        isapprox(parse(Float64,z[2]),ratio_test;rtol=1e-12) || error("Wrong current ratio: $row")
        isapprox(parse(Float64,z[3]),Jc(alpha);rtol=1e-10) || error("Wrong Jc: $row")
        isapprox(parse(Float64,z[4]),ratio_test*Jc(alpha);rtol=1e-10) || error("Wrong Jtest: $row")
        branches = [split(b,',')[2] for b in branch_rows if row_alpha(b)==alpha]
        sort(branches)==["inner","outer"] || error("Missing or duplicate branch rows for alpha=$alpha")
    end
    for row in branch_rows
        row_alpha(row) in seen || error("Branch exists without a completed pair row: $row")
    end
    return seen
end

function write_summary(path,header,rows; branches=false)
    ordered = sort(rows;by=row->branches ? (row_alpha(row),split(row,',')[2]) : (row_alpha(row),""))
    tmp = path*".resume_tmp"
    open(tmp,"w") do io
        println(io,header)
        for row in ordered
            println(io,row)
        end
    end
    mv(tmp,path;force=true)
end

function main()
    isdir(oldout) || error("Old 240 nm output directory not found: $oldout. Set ENV[\"LLG_XY_RESUME_DIR\"] to the original result folder.")
    # Prevent accidental writes to the original directory, including aliases.
    oldroot = realpath(oldout)
    outparent = dirname(out)
    isdir(outparent) || error("New output parent must exist: $outparent")
    newroot = ispath(out) ? realpath(out) : joinpath(realpath(outparent),basename(out))
    rel = relpath(newroot,oldroot)
    (rel == "." || !(rel == ".." || startswith(rel,"../") || startswith(rel,"..\\"))) &&
        error("New 200 nm output must not be the old 240 nm directory or inside it")
    rel2 = relpath(oldroot,newroot)
    (rel2 == "." || !(rel2 == ".." || startswith(rel2,"../") || startswith(rel2,"..\\"))) &&
        error("New 200 nm output must not contain the old 240 nm directory")
    println("Read-only 240 nm results: ",oldout)
    println("Separate 200 nm results: ",out)
    check_parameters(oldout; nx=240,ny=240,xc=120e-9,yc=120e-9)
    old_branch_rows = read_summary(joinpath(oldout,"summary_branches.csv"),branch_header)
    old_pair_rows = read_summary(joinpath(oldout,"summary_pairs.csv"),pair_header)
    old_done = check_summary_rows(old_pair_rows,old_branch_rows)

    bpath = joinpath(out,"summary_branches.csv")
    ppath = joinpath(out,"summary_pairs.csv")
    if isdir(out) && !isempty(readdir(out)) && !isfile(joinpath(out,"parameters.txt"))
        error("Existing 200 nm folder lacks parameters.txt; refusing to overwrite it: $out")
    end
    if isfile(bpath) || isfile(ppath)
        branch_rows = read_summary(bpath,branch_header)
        pair_rows = read_summary(ppath,pair_header)
        new_done = check_summary_rows(pair_rows,branch_rows)
        check_parameters(out)
    else
        branch_rows = String[]
        pair_rows = String[]
        new_done = Set{Float64}()
        if isfile(joinpath(out,"parameters.txt"))
            check_parameters(out)
        end
    end

    pending = Float64[]
    for alpha in alphas
        adir = @sprintf("alpha_%.3f",alpha)
        if alpha in old_done
            @printf("SKIP alpha=%.3f (recorded 240 nm pair)\n",alpha)
        elseif alpha in new_done
            @printf("SKIP alpha=%.3f (recorded 200 nm pair)\n",alpha)
        elseif alpha in protected_alphas
            @printf("SKIP alpha=%.3f (explicitly protected; no recorded pair verified here)\n",alpha)
        elseif alpha in keep_running_240
            @printf("DEFER alpha=%.3f (reserved for ongoing 240 nm run)\n",alpha)
        elseif ispath(joinpath(oldout,adir))
            @printf("DEFER alpha=%.3f (existing 240 nm partial directory; preserve it)\n",alpha)
        elseif ispath(joinpath(out,adir))
            @printf("DEFER alpha=%.3f (existing 200 nm partial directory; preserve it)\n",alpha)
        else
            push!(pending,alpha)
            @printf("PENDING alpha=%.3f, Jtest=%.9e A/m^2, Tmax=%d ns/phase\n",
                alpha,ratio_test*Jc(alpha),Tmax_ns(alpha))
        end
    end
    if isempty(pending)
        println("No unprotected missing alpha points to run. Deferred points are not marked complete.")
        return
    end

    mkpath(out)
    # Write the 200 nm initialization separately; never load a 240 nm spin array.
    # Repeated launches preserve the original 200 nm relaxation and parameters.
    if isfile(joinpath(out,"parameters.txt"))
        initdir = mktempdir(out;prefix="resume_"*Dates.format(now(),"yyyymmdd_HHMMSS")*"_",cleanup=false)
    else
        initdir = out
    end
    mstart,Q0,E0 = initial_state(initdir)
    if !isfile(bpath) && !isfile(ppath)
        write_summary(bpath,branch_header,branch_rows;branches=true)
        write_summary(ppath,pair_header,pair_rows)
    end
    open(joinpath(initdir,"resume_plan.txt"),"w") do io
        println(io,"old_240nm_directory = ",oldout)
        println(io,"old_240nm_recorded_pairs = ",sort(collect(old_done)))
        println(io,"new_200nm_recorded_pairs = ",sort(collect(new_done)))
        println(io,"explicitly_protected = ",sort(collect(protected_alphas)))
        println(io,"reserved_for_240nm = ",sort(collect(keep_running_240)))
        println(io,"pending = ",pending)
        println(io,"initialization = independent 200 nm SD relaxation")
        println(io,"The old Jc calibration is retained; finite-size verification is required for quantitative comparison")
        println(io,"Old results were not copied into the new summaries")
        println(io,"trajectory record_every = $record_every; console log_every = $log_every")
    end

    for alpha in pending
        # Check again immediately before starting a pair.
        adir = @sprintf("alpha_%.3f",alpha)
        if ispath(joinpath(out,adir)) || ispath(joinpath(oldout,adir))
            @printf("DEFER alpha=%.3f (directory appeared after the plan; no overwrite)\n",alpha)
            continue
        end
        inner = run_branch(mstart,alpha,:inner,Q0,E0)
        outer = run_branch(mstart,alpha,:outer,Q0,E0)
        p = compare_branches(inner,outer)
        push!(branch_rows,join(branch_row(alpha,inner),','))
        push!(branch_rows,join(branch_row(alpha,outer),','))
        push!(pair_rows,join((alpha,ratio_test,Jc(alpha),ratio_test*Jc(alpha),
            p.verdict,p.rinner,p.router,p.diff,p.period_rel_diff,p.rin,p.rout,
            p.dirin,p.dirout),','))
        write_summary(bpath,branch_header,branch_rows;branches=true)
        write_summary(ppath,pair_header,pair_rows)
        @printf("PAIR alpha=%.3f: %s, r_inner=%.6f nm, r_outer=%.6f nm, difference=%.6f nm\n",
            alpha,p.verdict,p.rinner,p.router,p.diff)
    end
    println("Saved 200 nm results in: ",out)
    println("Original 240 nm results remain unchanged: ",oldout)
end

main()
