using MicroMagnetic, CUDA, LinearAlgebra, Printf, Dates

set_backend("cuda")
set_precision(Float64)

# Physical parameters: identical to LLG_Fig2_X.jl.
const Nx, Ny = 240, 240
const d, h = 1e-9, 1e-9
const Lx, Ly = Nx*d, Ny*d
const x0, y0 = 120e-9, 120e-9

const Ms, A, D, K0 = 5.8e5, 15e-12, 3.5e-3, 8e5
const Keff = K0 - mu_0*Ms^2/2
const beta, P = 0.03, 0.5
const kappa, Rd = 0.05, 30e-9
const eta, Qref = 1.84, -1.0

# Single run corresponding to Fig. 3(a-f), not the scan in Fig. 3(g).
const alpha = 0.01
const Jdc_fit = 3.226024810659769e+11  # A/m^2, from the Fig. 3 fitted potential
const eps_damp = alpha*eta
const Jc_XY = eps_damp/sqrt(1+eps_damp^2)*Jdc_fit
const ratio = 0.06  # j0 / fitted static DC threshold
const J0 = ratio*Jdc_fit
const drive_factor = J0/Jc_XY
# Optimal two-axis control with Q=-1 and fixed eta.
const ca = Qref^2 + alpha*beta*eta^2
const cb = Qref*(alpha-beta)*eta
const cab = hypot(ca,cb)
const rm_nm = 25.7758810201261      # Maximum restoring-force radius in Fig. 3
const dt, resc = 50e-12, 80e-9      # Feedback interval and escape radius
const Tmax = 300e-9                 # Maximum simulated time; stop earlier at R=80 nm
const MEV = 1.602176634e-22

const out = joinpath(@__DIR__, "LLG_Fig3_XY_alpha001_j06pct_" * Dates.format(now(),"yyyymmdd_HHMMSS"))
mkpath(out)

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

# Use the measured LLG position relative to the defect center.
# J has fixed magnitude J0; its direction makes the current-induced
# velocity radially outward in the rigid Thiele model.
# At the origin choose the same initial current (+J0,0) as Fig. 3.
function feedback(x,y,r,n)
    if n == 1 || r < 1e-15
        return J0,0.0
    end
    return -J0*(ca*x+cb*y)/(cab*r), -J0*(ca*y-cb*x)/(cab*r)
end

function initial_state()
    sim = make_sim(joinpath(out,"relax"))
    if isempty(ARGS)
        init_m0(sim,m0)
        relax(sim;max_steps=20000,stopping_dmdt=0.01,save_m_every=-1)
    else
        @assert length(ARGS)==1 "Usage: julia LLG_Fig3_XY.jl [relaxed.ovf]"
        saved = abspath(ARGS[1])
        @assert isfile(saved) "Cannot find requested relaxed.ovf"
        ovf = read_ovf(saved)
        @assert (ovf.xnodes,ovf.ynodes,ovf.znodes)==(Nx,Ny,1) "Mesh mismatch"
        @assert all(isapprox.((ovf.xstepsize,ovf.ystepsize,ovf.zstepsize),(d,d,h))) "Cell mismatch"
        init_m0(sim,ovf.data;norm=false)
        println("Loaded Fig. 2 relaxed state: ",saved)
    end
    m = Array(sim.spin)
    x,y,r,Q,Rsk = observe(m)
    @assert isfinite(r) && r<1e-9 && abs(Q-Qref)<0.2 && Rsk>0 "Invalid initial state"
    @printf("Initial: Q=%.6f, Rsk=%.3f nm, r=%.6f nm\n",Q,Rsk*1e9,r*1e9)
    save_ovf(sim,joinpath(out,"relaxed"))
    save_vtk(sim,joinpath(out,"relaxed"))
    return m
end

function save_parameters()
    open(joinpath(out,"parameters.txt"),"w") do io
        for (key,val) in pairs((;Nx,Ny,d,h,x0,y0,Ms,A,D,K0,Keff,
            alpha,beta,P,kappa,Rd,eta,Qref,Jdc_fit,Jc_XY,drive_factor,ratio,J0,ca,cb,rm_nm,dt,resc,Tmax))
            println(io,"$key = $val")
        end
        println(io,"pbc = xy")
        println(io,"explicit_demag = false")
        println(io,"temperature = 0 K")
        println(io,"MicroMagnetic = $(pkgversion(MicroMagnetic))")
        println(io,"control = two-axis position feedback with fixed eta, not prescribed Thiele current waveform")
        println(io,"Jx=-J0*(ca*x+cb*y)/(cab*r), Jy=-J0*(ca*y-cb*x)/(cab*r)")
        println(io,"First interval: (J0,0)")
        println(io,"initial_state = ",isempty(ARGS) ? "fresh relaxation" : abspath(ARGS[1]))
        println(io,"trajectory.csv: x,y relative to defect center; r is center displacement")
        println(io,"trajectory.csv: current is that used during the preceding interval; t=0 is initial current")
        println(io,"turns.csv: clockwise crossings of the positive x axis, linearly interpolated between samples")
        println(io,"R_nm in trajectory.csv is the skyrmion core radius, not the escape radius")
        println(io,"t_first_80nm_ns is the first sampled time with r>=80 nm")
    end
end

function main()
    println("Output: ",out)
    @printf("Fig. 3: alpha=%.3f, Jdc=%.12e, Jc_XY=%.12e, J0=%.12e A/m^2\n",alpha,Jdc_fit,Jc_XY,J0)
    @printf("J0/Jc_XY=%.3f, feedback interval=%.1f ps\n",drive_factor,dt*1e12)
    save_parameters()
    m = initial_state()

    sim = make_sim(joinpath(out,"llg"))
    set_driver(sim;driver="LLG",alpha=alpha)
    jx,jy = Ref(J0),Ref(0.0)
    add_stt(sim;model=:zhang_li,Ms=Ms,P=P,xi=beta,
            J=(1e12,0.0,0.0),ft=t->jx[]/1e12,name="stt_x")
    add_stt(sim;model=:zhang_li,Ms=Ms,P=P,xi=beta,
            J=(0.0,1e12,0.0),ft=t->jy[]/1e12,name="stt_y")
    MicroMagnetic.reset_integrator!(sim.driver.integrator)
    init_m0(sim,m;norm=false)

    x,y,r,Q,Rsk = observe(m)
    Q0 = Q
    E0 = energies(sim,m,0.0)
    t = 0.0
    rmax = r
    status = "time_limit"
    nturn = 0
    last_turn_t,last_turn_r = NaN,NaN

    open(joinpath(out,"trajectory.csv"),"w") do io
        open(joinpath(out,"turns.csv"),"w") do turns
            println(io,"t_ns,Jx_A_m2,Jy_A_m2,Jabs_A_m2,x_nm,y_nm,r_nm,vx_m_s,vy_m_s,v_m_s,Q,R_nm,Etotal_meV,Eex_meV,Edmi_meV,Eanis_meV,Edef_meV,V_meV,dEdef_meV,dEhom_meV")
            println(io,join((0.0,J0,0.0,J0,x*1e9,y*1e9,r*1e9,
                0.0,0.0,0.0,Q,Rsk*1e9,E0...,0.0,0.0,0.0),','))
            println(turns,"turn,t_ns,r_nm,dr_nm,vr_m_s")
            flush(io)
            flush(turns)

            for n in 1:round(Int,Tmax/dt)
                # Update both components using the state at the interval start.
                jx[],jy[] = feedback(x,y,r,n)
                @assert isapprox(hypot(jx[],jy[]),J0;rtol=1e-12) "Current magnitude mismatch"

                # Local-time integration as in the previous XY scan.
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
                x,y,r,Q,Rsk = observe(m)
                vx = wrap(x-xold,Lx)/dt
                vy = wrap(y-yold,Ly)/dt
                E = energies(sim,m,dt)
                V = E[1]-E0[1]
                dp = E[5]-E0[5]

                println(io,join((t*1e9,jx[],jy[],hypot(jx[],jy[]),x*1e9,y*1e9,r*1e9,
                    vx,vy,hypot(vx,vy),Q,Rsk*1e9,E...,V,dp,V-dp),','))
                flush(io)

                if !isfinite(r) || !isfinite(Q) || abs(Q-Q0)>0.2 || Rsk==0
                    status = "topology_changed"
                    break
                end
                rmax = max(rmax,r)

                if n==1 || n%20==0 || r>=resc
                    @printf("t=%.3f ns, Jx=%+.3e, Jy=%+.3e, x=%.4f nm, y=%.4f nm, r=%.4f nm, Q=%.6f, V=%.4f meV\n",
                        t*1e9,jx[],jy[],x*1e9,y*1e9,r*1e9,Q,V)
                end
                # Poincare section: clockwise crossing of positive x axis.
                if yold>=0 && y<0
                    f = yold/(yold-y)
                    xc = xold+f*(x-xold)
                    if xc>1e-9
                        tc = (n-1+f)*dt*1e9
                        rc = (rold+f*(r-rold))*1e9
                        nturn += 1
                        dr = rc-last_turn_r
                        vr = dr/(tc-last_turn_t)
                        println(turns,join((nturn,tc,rc,dr,vr),','))
                        flush(turns)
                        last_turn_t,last_turn_r = tc,rc
                    end
                end
                if r>=resc
                    status = "escaped"
                    break
                end
            end
        end
    end

    tdep = status=="escaped" ? t*1e9 : NaN
    open(joinpath(out,"summary.csv"),"w") do io
        println(io,"alpha,J0_A_m2,Jdc_fit_A_m2,Jc_XY_A_m2,J0_over_Jc_XY,J0_over_Jdc,dt_ps,status,t_end_ns,t_first_80nm_ns,nturn_crossings,rmax_nm,x_final_nm,y_final_nm,r_final_nm,Q_final,Rsk_final_nm")
        println(io,join((alpha,J0,Jdc_fit,Jc_XY,drive_factor,ratio,dt*1e12,status,t*1e9,tdep,
            nturn,rmax*1e9,x*1e9,y*1e9,r*1e9,Q,Rsk*1e9),','))
    end
    if status!="integration_failed"
        save_vtk(sim,joinpath(out,"final"))
        save_ovf(sim,joinpath(out,"final"))
    end
    @printf("%s: t=%.3f ns, rmax=%.4f nm, positive-x crossings=%d\n",status,t*1e9,rmax*1e9,nturn)
    println("Saved in: ",out)
end

main()
