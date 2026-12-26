# Two-axis escape sweep, 240 nm film (rerun implementation).
# Only lateral mesh, defect center and output prefix changed from legacy/Rd30_XY_alpha_scan_103.jl.
using MicroMagnetic, CUDA, LinearAlgebra, Printf, Dates

set_backend("cuda")
set_precision(Float64)

# Physical parameters: identical to the previous XY feedback simulation.
const Nx, Ny = 240, 240
const d, h = 1e-9, 1e-9
const Lx, Ly = Nx*d, Ny*d
const x0, y0 = 120e-9, 120e-9
const Ms, A, D, K0 = 5.8e5, 15e-12, 3.5e-3, 8e5
const Keff = K0 - mu_0*Ms^2/2
const beta, P = 0.03, 0.5
const kappa, Rd = 0.05, 30e-9
const eta, Qref = 1.84, -1.0
const alphas = [0.005, 0.010, 0.015, 0.020, 0.030, 0.040, 0.050]
const ratio = 1.03
const alpha_ref, Jc_ref = 0.01, 5.935058155e9
const dt, resc = 50e-12, 80e-9
const vtk_every = round(Int, 100e-9/dt)
const MEV = 1.602176634e-22

# Exact damping dependence of the rigid, isotropic Thiele threshold (|Q|=1).
g(alpha) = alpha*eta/sqrt(1+(alpha*eta)^2)
Jc(alpha) = Jc_ref*g(alpha)/g(alpha_ref)
# Time scale for the upper time limit, not an escape-time prediction.
s(alpha) = (1+(alpha*eta)^2)/alpha
Tmax_ns(alpha) = ceil(Int,3500*s(alpha)/s(alpha_ref))

const out = joinpath(@__DIR__, "LLG_240nm_Rd30_XY_alpha_scan_reproduction_" * Dates.format(now(),"yyyymmdd_HHMMSS"))
mkpath(out)

const mesh = FDMesh(nx=Nx,ny=Ny,nz=1,dx=d,dy=d,dz=h,pbc="xy")
wrap(x,L) = mod(x+L/2,L)-L/2
const X = [wrap((i-0.5)*d-x0,Lx) for i in 1:Nx]
const Y = [wrap((j-0.5)*d-y0,Ly) for j in 1:Ny]
const dK = [-kappa*K0*exp(-(x^2+y^2)/Rd^2) for x in X,y in Y]
const phaseX = cis.(2pi.*X./Lx)
const phaseY = cis.(2pi.*Y./Ly)
const qbuf = zeros(Nx*Ny)

function m0(i,j,k,dx,dy,dz)
    x,y = X[i],Y[j]
    r = hypot(x,y)
    r==0 && return (0.0,0.0,-1.0)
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

function observe(m)
    MicroMagnetic.compute_skyrmion_number(qbuf,m,mesh)
    Q = sum(qbuf)
    R = sqrt(count(z->z<0,@view(m[3:3:end]))*d^2/pi)
    (!isfinite(Q) || abs(Q)<0.5) && return NaN,NaN,NaN,Q,R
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

function initial_state()
    sim = make_sim(joinpath(out,"relax"))
    saved = ""
    # Optionally specify the relaxed OVF from the previous alpha=0.01 run.
    if !isempty(ARGS)
        saved = isdir(ARGS[1]) ? joinpath(ARGS[1],"Rd30nm","relaxed.ovf") : ARGS[1]
        @assert isfile(saved) "Cannot find requested relaxed.ovf"
    else
        candidates = [joinpath(p,"Rd30nm","relaxed.ovf") for p in readdir(@__DIR__;join=true)
                      if startswith(basename(p),"pinning_") && isfile(joinpath(p,"Rd30nm","relaxed.ovf"))]
        if !isempty(candidates)
            saved = last(sort(candidates;by=mtime))
        end
    end
    if isfile(saved)
        ovf = read_ovf(saved)
        @assert (ovf.xnodes,ovf.ynodes,ovf.znodes)==(Nx,Ny,1) "Mesh mismatch"
        @assert all(isapprox.((ovf.xstepsize,ovf.ystepsize,ovf.zstepsize),(d,d,h))) "Cell mismatch"
        init_m0(sim,ovf.data;norm=false)
        println("Loaded: ",saved)
    else
        init_m0(sim,m0)
    end
    relax(sim;max_steps=20000,stopping_dmdt=0.01,save_m_every=-1)
    m = Array(sim.spin)
    x,y,r,Q,R = observe(m)
    @assert isfinite(r) && r<1e-9 && abs(Q-Qref)<0.2 && R>0 "Invalid initial state"
    @printf("Initial: Q=%.6f, R=%.3f nm, r=%.3f nm\n",Q,R*1e9,r*1e9)
    save_ovf(sim,joinpath(out,"relaxed"))
    save_vtk(sim,joinpath(out,"relaxed"))

    open(joinpath(out,"parameters.txt"),"w") do io
        for (k,v) in pairs((;Nx,Ny,d,h,x0,y0,Ms,A,D,K0,Keff,beta,P,kappa,Rd,eta,Qref,alphas,ratio,alpha_ref,Jc_ref,dt,resc,vtk_every,saved))
            println(io,"$k = $v")
        end
        println(io,"pbc = xy\ntemperature = 0 K\nexplicit_demag = false\nMicroMagnetic = $(pkgversion(MicroMagnetic))")
        println(io,"Jc(alpha) = Jc_ref*g(alpha)/g(alpha_ref), g(alpha) = alpha*eta/sqrt(1+(alpha*eta)^2)")
        println(io,"Jx,Jy,Jabs: current during preceding interval; at t=0, initial current")
        println(io,"feedback: a=Qref^2+alpha*beta*eta^2, b=Qref*(alpha-beta)*eta")
        println(io,"Jx=-J0*(a*x+b*y)/(hypot(a,b)*r), Jy=-J0*(a*y-b*x)/(hypot(a,b)*r)")
        println(io,"The first interval uses (J0,0). Integrator time is local to each feedback interval.")
        println(io,"tau_ns = alpha*t_ns/(1+(alpha*eta)^2)")
    end
    return m
end

function run_case(mstart,alpha)
    Jcrit = Jc(alpha)
    J0 = ratio*Jcrit
    Tmax = Tmax_ns(alpha)
    a = Qref^2 + alpha*beta*eta^2
    b = Qref*(alpha-beta)*eta
    ab = hypot(a,b)
    tau_factor = 1/s(alpha)

    dir = joinpath(out,@sprintf("alpha_%.3f",alpha))
    vtkdir = joinpath(dir,"vtk")
    mkpath(vtkdir)
    @printf("\n===== alpha=%.3f, Jc=%.9e, J0=%.9e A/m^2, Tmax=%d ns =====\n",alpha,Jcrit,J0,Tmax)

    # Independent LLG simulation for each alpha, with the same relaxed state.
    sim = make_sim(joinpath(dir,"llg"))
    set_driver(sim;driver="LLG",alpha=alpha)
    jx,jy = Ref(J0),Ref(0.0)
    add_stt(sim;model=:zhang_li,Ms=Ms,P=P,xi=beta,J=(1e12,0.0,0.0),ft=t->jx[]/1e12,name="stt_x")
    add_stt(sim;model=:zhang_li,Ms=Ms,P=P,xi=beta,J=(0.0,1e12,0.0),ft=t->jy[]/1e12,name="stt_y")

    m = copy(mstart)
    MicroMagnetic.reset_integrator!(sim.driver.integrator)
    init_m0(sim,m;norm=false)
    x,y,r,Q,R = observe(m)
    Q0 = Q
    E0 = energies(sim,m,0.0)
    t = 0.0
    rmax = r
    status = "time_limit"
    k = 0
    last_turn_t,last_turn_r = NaN,NaN

    open(joinpath(dir,"trajectory.csv"),"w") do io
        open(joinpath(dir,"turns.csv"),"w") do turns
            println(io,"t_ns,Jx_A_m2,Jy_A_m2,Jabs_A_m2,x_nm,y_nm,r_nm,vx_m_s,vy_m_s,v_m_s,Q,R_nm,Etotal_meV,Eex_meV,Edmi_meV,Eanis_meV,Edef_meV,V_meV,dEdef_meV,dEhom_meV,tau_ns")
            println(io,join((0.0,jx[],jy[],J0,x*1e9,y*1e9,r*1e9,0.0,0.0,0.0,Q,R*1e9,E0...,0.0,0.0,0.0,0.0),','))
            println(turns,"turn,t_ns,r_nm,dr_nm,vr_m_s")
            save_vtk(sim,joinpath(vtkdir,"m_000000000ps"))
            flush(io)

            for n in 1:round(Int,Tmax*1e-9/dt)
                if n==1 || r<1e-15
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
                xold,yold,rold = x,y,r
                x,y,r,Q,R = observe(m)
                vx,vy = wrap(x-xold,Lx)/dt,wrap(y-yold,Ly)/dt
                E = energies(sim,m,dt)
                V,dp = E[1]-E0[1],E[5]-E0[5]
                println(io,join((t*1e9,jx[],jy[],hypot(jx[],jy[]),x*1e9,y*1e9,r*1e9,vx,vy,hypot(vx,vy),Q,R*1e9,E...,V,dp,V-dp,t*1e9*tau_factor),','))

                if !isfinite(r) || !isfinite(Q) || abs(Q-Q0)>0.2 || R==0
                    status = "topology_changed"
                    break
                end
                rmax = max(rmax,r)
                if n==1 || n%20==0 || r>=resc
                    @printf("t=%.3f ns, Jx=%+.3e, Jy=%+.3e, x=%.3f nm, y=%.3f nm, r=%.3f nm, Q=%.6f, V=%.3f meV\n",t*1e9,jx[],jy[],x*1e9,y*1e9,r*1e9,Q,V)
                    flush(io)
                end
                if n%vtk_every==0
                    save_vtk(sim,joinpath(vtkdir,@sprintf("m_%09dps",round(Int,t*1e12))))
                end
                if r>=resc
                    status = "escaped"
                    break
                end

                # Poincare section: clockwise crossing of the positive x axis.
                if yold>=0 && y<0
                    f = yold/(yold-y)
                    xc = xold+f*(x-xold)
                    if xc>1e-9
                        tc = (n-1+f)*dt*1e9
                        rc = (rold+f*(r-rold))*1e9
                        k += 1
                        dr = rc-last_turn_r
                        vr = dr/(tc-last_turn_t)
                        println(turns,join((k,tc,rc,dr,vr),','))
                        flush(turns)
                        if k>1
                            @printf("Turn %d: t=%.3f ns, r=%.6f nm, dr=%+.6f nm, vr=%+.6f m/s\n",k,tc,rc,dr,vr)
                        end
                        last_turn_t,last_turn_r = tc,rc
                    end
                end
            end
        end
    end

    if status!="integration_failed"
        save_vtk(sim,joinpath(vtkdir,"final"))
        save_ovf(sim,joinpath(dir,"final"))
    end
    tdep = status=="escaped" ? t*1e9 : NaN
    @printf("alpha=%.3f, %s: t=%.3f ns, rmax=%.3f nm\n",alpha,status,t*1e9,rmax*1e9)
    return (alpha,ratio,Jcrit,J0,Tmax,status,t*1e9,tdep,tdep*tau_factor,rmax*1e9,x*1e9,y*1e9,r*1e9,Q)
end

function main()
    println("Output: ",out)
    mstart = initial_state()
    open(joinpath(out,"summary.csv"),"w") do io
        println(io,"alpha,J_over_Jc,Jc_A_m2,J0_A_m2,Tmax_ns,status,t_end_ns,t_first_80nm_ns,tau_dep_ns,rmax_nm,x_final_nm,y_final_nm,r_final_nm,Q_final")
        for alpha in alphas
            result = run_case(mstart,alpha)
            println(io,join(result,','))
            flush(io)
        end
    end
    println("Saved in: ",out)
end

main()
