using MicroMagnetic, CUDA, LinearAlgebra, Printf, Dates

set_backend("cuda")
set_precision(Float64)

# Physical parameters (same circular defect as the uniaxial simulation)
const Nx, Ny = 240, 240
const d, h = 1e-9, 1e-9
const Lx, Ly = Nx*d, Ny*d
const x0, y0 = Lx/2, Ly/2
const Ms, A, D, K0 = 5.8e5, 15e-12, 3.5e-3, 8e5
const Keff = K0 - mu_0*Ms^2/2
const alpha, beta, P = 0.01, 0.03, 0.5
const kappa, Rd = 0.05, 30e-9
const eta, Qref = 1.84, -1.0
const Jc = 5.935058155e9
# (J/Jc, maximum duration in ns), in the desired scan order.
const benchmark = false  # true: validate smaller box at J0 = 8e9 first
const cases = benchmark ? [(8e9/Jc,800)] :
    [(1.03,3500), (1.05,2500), (1.06,2500),
     (1.07,2000), (1.08,2000), (1.09,2000), (1.10,2000)]
const stop_on_escape = true  # false: run every case

# Early stop: compare radii at the same azimuth (clockwise +x crossings).
# A finite-time convergence test, not a mathematical proof of pinning.
const rc_nm = 25.77538195
const pin_margin_nm = 1.5
const pin_turns = 12              # two consecutive blocks of six turns
const pin_span_nm = 0.05          # maximum radial spread over 12 turns
const pin_speed = 5e-4            # m/s = nm/ns, for EACH six-turn block
const early_stop = true
const dt, resc = 50e-12, 80e-9
const sample_every = round(Int, 1e-9/dt)  # save full energy/trajectory every 1 ns
const vtk_every = round(Int, 100e-9/dt)
const MEV = 1.602176634e-22

# Optimal current direction, with the same signs as the uniaxial feedback.
const a = Qref^2 + alpha*beta*eta^2
const b = Qref*(alpha-beta)*eta
const ab = hypot(a,b)

const out = joinpath(@__DIR__, "LLG_Rd30_XY_threshold_scan_240x240_" * Dates.format(now(),"yyyymmdd_HHMMSS"))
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

function optimal_current(x,y,J0)
    r = hypot(x,y)
    r < 1e-15 && return (J0,0.0)
    return (-J0*(a*x+b*y)/(ab*r),
            -J0*(a*y-b*x)/(ab*r))
end

function initial_state()
    sim = Sim(mesh;driver="SD",name=joinpath(out,"relax"))
    set_Ms(sim,Ms)
    add_exch(sim,A)
    add_dmi(sim,D;type="interfacial")
    add_anis(sim,vec(Keff.+dK);axis=(0,0,1))

    # Optional: julia script.jl /path/to/relaxed.ovf
    saved = ""
    if !isempty(ARGS)
        saved = isdir(ARGS[1]) ? joinpath(ARGS[1],"Rd30nm","relaxed.ovf") : ARGS[1]
        @assert isfile(saved) "Cannot find requested relaxed.ovf"
    end
    if isfile(saved)
        ovf = read_ovf(saved)
        @assert (ovf.xnodes,ovf.ynodes,ovf.znodes)==(Nx,Ny,1) "Mesh mismatch: use a relaxed OVF with the same Nx, Ny, nz, or run without an OVF"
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
        for (k,v) in pairs((;Nx,Ny,d,h,x0,y0,Ms,A,D,K0,Keff,alpha,beta,P,kappa,Rd,eta,Qref,a,b,Jc,benchmark,cases,stop_on_escape,early_stop,rc_nm,pin_margin_nm,pin_turns,pin_span_nm,pin_speed,dt,resc,sample_every,vtk_every,saved))
            println(io,"$k = $v")
        end
        println(io,"pbc = xy\ntemperature = 0 K\nexplicit_demag = false\nMicroMagnetic = $(pkgversion(MicroMagnetic))")
        println(io,"Jx,Jy,Jabs: current during preceding interval; at t=0, initial current")
        println(io,"feedback: Jx=-J0*(a*x+b*y)/(hypot(a,b)*r), Jy=-J0*(a*y-b*x)/(hypot(a,b)*r)")
        println(io,"The first interval uses (J0,0). Integrator time is local to each feedback interval.")
        println(io,"Position and topology evaluated every dt; full energy and trajectory saved every sample_every steps and at termination.")
    end
    return sim,m
end

function run_case(sim,mstart,jx,jy,ratio,Tmax_ns)
    J0 = ratio*Jc
    Tmax = Tmax_ns*1e-9
    dir = joinpath(out,@sprintf("ratio_%.2f",ratio))
    vtkdir = joinpath(dir,"vtk")
    mkpath(vtkdir)
    @printf("\n===== J/Jc=%.2f, J0=%.9e A/m^2, Tmax=%d ns =====\n",ratio,J0,Tmax_ns)
    m = copy(mstart)
    jx[],jy[] = J0,0.0
    MicroMagnetic.reset_integrator!(sim.driver.integrator)
    init_m0(sim,m;norm=false)

    x,y,r,Q,R = observe(m)
    Q0 = Q
    E0 = energies(sim,m,0.0)
    t = 0.0
    rmax = r
    status = "time_limit"
    turn_t = Float64[]            # ns
    turn_r = Float64[]            # nm

    open(joinpath(dir,"trajectory.csv"),"w") do io
        open(joinpath(dir,"turns.csv"),"w") do turns
            println(turns,"turn,t_ns,r_nm,dr_nm,vr_m_s,vr_first_half_m_s,vr_second_half_m_s,span_nm")
            println(io,"t_ns,Jx_A_m2,Jy_A_m2,Jabs_A_m2,x_nm,y_nm,r_nm,vx_m_s,vy_m_s,v_m_s,Q,R_nm,Etotal_meV,Eex_meV,Edmi_meV,Eanis_meV,Edef_meV,V_meV,dEdef_meV,dEhom_meV")
            println(io,join((0.0,jx[],jy[],J0,x*1e9,y*1e9,r*1e9,0.0,0.0,0.0,Q,R*1e9,E0...,0.0,0.0,0.0),','))
            save_vtk(sim,joinpath(vtkdir,"m_000000000ps"))
            flush(io)

            nsteps = round(Int,Tmax/dt)
            for n in 1:nsteps
                if n==1
                    jx[],jy[] = J0,0.0
                else
                    jx[],jy[] = optimal_current(x,y,J0)
                end
                @assert isapprox(hypot(jx[],jy[]),J0;rtol=1e-12) "Current magnitude mismatch"

                # The current is constant during this interval. Restart the adaptive
                # integrator after changing it, preserving the previous magnetization.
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
                if !isfinite(r) || !isfinite(Q) || abs(Q-Q0)>0.2 || R==0
                    status = "topology_changed"
                else
                    rmax = max(rmax,r)
                    if r>=resc
                        status = "escaped"
                    end
                end

                # Poincare section: clockwise passage through the positive x axis.
                # Interpolate the time and radius to the crossing (not just the nearest step).
                if status == "time_limit" && yold >= 0 && y < 0
                    f = yold/(yold-y)
                    xc = xold + f*(x-xold)
                    if xc > 1e-9
                        push!(turn_t,(n-1+f)*dt*1e9)
                        push!(turn_r,(rold+f*(r-rold))*1e9)
                        k = length(turn_r)
                        dr = k>1 ? turn_r[k]-turn_r[k-1] : NaN
                        vr = k>1 ? dr/(turn_t[k]-turn_t[k-1]) : NaN
                        v1,v2,span = NaN,NaN,NaN
                        pinned = false
                        if k>=pin_turns+1
                            i = k-pin_turns
                            j = k-pin_turns÷2
                            v1 = (turn_r[j]-turn_r[i])/(turn_t[j]-turn_t[i])
                            v2 = (turn_r[k]-turn_r[j])/(turn_t[k]-turn_t[j])
                            rr = @view turn_r[i:k]
                            span = maximum(rr)-minimum(rr)
                            # Stay clearly on the inner side of the fitted bottleneck.
                            # Require small drift in both blocks AND a small total spread.
                            pinned = maximum(rr)<rc_nm-pin_margin_nm &&
                                     span< pin_span_nm &&
                                     max(abs(v1),abs(v2))<pin_speed
                        end
                        println(turns,join((k,turn_t[k],turn_r[k],dr,vr,v1,v2,span),','))
                        flush(turns)
                        if k>1
                            @printf("Turn %d: t=%.3f ns, r=%.6f nm, dr=%+.6f nm, vr=%+.6f m/s\n",k,turn_t[k],turn_r[k],dr,vr)
                        end
                        if early_stop && pinned
                            status = "pinned_converged"
                            @printf("Early stop: %d turns, span=%.6f nm, mean vr=(%+.6e,%+.6e) m/s\n",pin_turns,span,v1,v2)
                        end
                    end
                end
                # Position feedback remains at 50 ps. Energy and disk I/O are not
                # needed at every feedback step; keep the final sample as well.
                if n==1 || n%sample_every==0 || n==nsteps || status!="time_limit"
                    E = energies(sim,m,dt)
                    V,dp = E[1]-E0[1],E[5]-E0[5]
                    println(io,join((t*1e9,jx[],jy[],hypot(jx[],jy[]),x*1e9,y*1e9,r*1e9,vx,vy,hypot(vx,vy),Q,R*1e9,E...,V,dp,V-dp),','))
                    @printf("t=%.3f ns, Jx=%+.3e, Jy=%+.3e, x=%.3f nm, y=%.3f nm, r=%.3f nm, Q=%.6f, V=%.3f meV\n",t*1e9,jx[],jy[],x*1e9,y*1e9,r*1e9,Q,V)
                    flush(io)
                end
                if n%vtk_every==0
                    save_vtk(sim,joinpath(vtkdir,@sprintf("m_%09dps",round(Int,t*1e12))))
                end
                status!="time_limit" && break
            end
        end
    end

    if status!="integration_failed"
        save_vtk(sim,joinpath(vtkdir,"final"))
        save_ovf(sim,joinpath(dir,"final"))
    end
    @printf("ratio=%.2f, %s: t=%.3f ns, rmax=%.3f nm\n",ratio,status,t*1e9,rmax*1e9)
    return (alpha,ratio,J0,Tmax_ns,status,t*1e9,status=="escaped" ? t*1e9 : NaN,rmax*1e9,x*1e9,y*1e9,r*1e9,Q)
end

function main()
    println("Output: ",out)
    @printf("alpha=%.3f, eta=%.4f, Jc=%.9e A/m^2\n",alpha,eta,Jc)
    sim,mstart = initial_state()
    set_driver(sim;driver="LLG",alpha=alpha)

    jx, jy = Ref(0.0), Ref(0.0)
    add_stt(sim;model=:zhang_li,Ms=Ms,P=P,xi=beta,J=(1e12,0.0,0.0),ft=t->jx[]/1e12,name="stt_x")
    add_stt(sim;model=:zhang_li,Ms=Ms,P=P,xi=beta,J=(0.0,1e12,0.0),ft=t->jy[]/1e12,name="stt_y")

    open(joinpath(out,"summary.csv"),"w") do io
        println(io,"alpha,J_over_Jc,J0_A_m2,Tmax_ns,status,t_end_ns,t_first_80nm_ns,rmax_nm,x_final_nm,y_final_nm,r_final_nm,Q_final")
        for (ratio,Tmax_ns) in cases
            result = run_case(sim,mstart,jx,jy,ratio,Tmax_ns)
            println(io,join(result,','))
            flush(io)
            status = result[5]
            # A time limit is not proof of permanent pinning.
            if status == "pinned_converged"
                println("Converged inner orbit (numerical criterion); continuing the scan.")
            elseif status == "time_limit"
                println("No escape within Tmax; inconclusive, continuing the scan.")
            elseif status == "escaped"
                stop_on_escape && break
            else
                println("Unexpected simulation status; stop and inspect: ",status)
                break
            end
        end
    end
    println("Saved in: ",out)
end

main()
