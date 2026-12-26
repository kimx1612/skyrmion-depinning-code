using MicroMagnetic, CUDA, LinearAlgebra, Printf, Dates

set_backend("cuda")
set_precision(Float64)

# Physical parameters
const Nx, Ny = 240, 240
const d, h = 1e-9, 1e-9
const Lx, Ly = Nx*d, Ny*d
const x0, y0 = Lx/2, Ly/2

const Ms, A, D, K0 = 5.8e5, 15e-12, 3.5e-3, 8e5
const Keff = K0 - mu_0*Ms^2/2
const beta, P = 0.03, 0.5
const kappa, Rd = 0.05, 30e-9
const eta, Qref = 1.709992839786, -1.0
const dt, resc = 50e-12, 80e-9
const vtk_every = round(Int,100e-9/dt)
const MEV = 1.602176634e-22

# (name, alpha, Jmax in A/m^2, Tmax in s)
const cases = [
    ("alpha_0p01",  0.01,  1.04e10, 1000e-9),
    ("alpha_0p005", 0.005, 5.20e9, 2000e-9)
]

const out = joinpath(
    @__DIR__,
    "LLG_Rd30_feedback_scan_240x240_" *
    Dates.format(now(),"yyyymmdd_HHMMSS")
)

mkpath(out)
println("Output: ",out)

const mesh = FDMesh(
    nx=Nx,ny=Ny,nz=1,
    dx=d,dy=d,dz=h,pbc="xy"
)

wrap(x,L) = mod(x+L/2,L)-L/2

const X = [wrap((i-0.5)*d-x0,Lx) for i in 1:Nx]
const Y = [wrap((j-0.5)*d-y0,Ly) for j in 1:Ny]

const dK = [
    -kappa*K0*exp(-(x^2+y^2)/Rd^2)
    for x in X,y in Y
]

const phaseX = cis.(2pi.*X./Lx)
const phaseY = cis.(2pi.*Y./Ly)
const qbuf = zeros(Nx*Ny)

function make_sim(name)
    sim = Sim(mesh;driver="SD",name=name)
    set_Ms(sim,Ms)
    add_exch(sim,A)
    add_dmi(sim,D;type="interfacial")
    add_anis(sim,vec(Keff.+dK);axis=(0,0,1))
    return sim
end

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

    if !isfinite(Q) || abs(Q)<0.5
        return NaN,NaN,NaN,Q,R
    end

    q = reshape(qbuf,Nx,Ny)

    x = Lx/(2pi)*angle(dot(vec(sum(q,dims=2)),phaseX)/Q)
    y = Ly/(2pi)*angle(dot(vec(sum(q,dims=1)),phaseY)/Q)

    return x,y,hypot(x,y),Q,R
end

# Dissipation tensor from the instantaneous magnetization (periodic x,y).
function dynamic_eta(m,Q)
    if !isfinite(Q) || abs(Q)<0.5
        return (NaN,NaN,NaN,NaN,NaN)
    end

    M = reshape(m,3,Nx,Ny)
    xx,yy,xy,s2 = 0.0,0.0,0.0,0.0

    @inbounds for j in 1:Ny, i in 1:Nx
        im1,ip1 = mod1(i-1,Nx),mod1(i+1,Nx)
        im2,ip2 = mod1(i-2,Nx),mod1(i+2,Nx)
        jm1,jp1 = mod1(j-1,Ny),mod1(j+1,Ny)
        jm2,jp2 = mod1(j-2,Ny),mod1(j+2,Ny)

        for k in 1:3
            ax = M[k,ip1,j]-M[k,im1,j]
            ay = M[k,i,jp1]-M[k,i,jm1]

            # Fourth-order central differences, multiplied by cell size d.
            gx = (8ax-(M[k,ip2,j]-M[k,im2,j]))/12
            gy = (8ay-(M[k,i,jp2]-M[k,i,jm2]))/12

            xx += gx^2
            yy += gy^2
            xy += gx*gy

            # Second-order mean eta, for checking derivative discretization.
            s2 += (ax^2+ay^2)/4
        end
    end

    # d^2 from area integration cancels the d^-2 from derivatives.
    norm = 4pi*abs(Q)
    return (xx/norm,yy/norm,xy/norm,(xx+yy)/(2norm),s2/(2norm))
end

function energies(sim,m,t)
    MicroMagnetic.compute_system_energy(sim,sim.spin,t)

    ex = sum(sim.interactions[1].energy)
    dm = sum(sim.interactions[2].energy)
    an = sum(sim.interactions[3].energy)

    defect = d^2*h*sum(
        dK[i]*(1-m[3i]^2) for i in eachindex(dK)
    )

    return (ex+dm+an,ex,dm,an,defect)./MEV
end

function initial_state()

    sim = make_sim(joinpath(out,"relax"))
    saved = ""

    if !isempty(ARGS)
        saved = isdir(ARGS[1]) ?
            joinpath(ARGS[1],"Rd30nm","relaxed.ovf") :
            ARGS[1]

        @assert isfile(saved) "Cannot find requested relaxed.ovf"

    else
        candidates = [
            joinpath(p,"Rd30nm","relaxed.ovf")
            for p in readdir(@__DIR__;join=true)
            if startswith(basename(p),"pinning_") &&
               isfile(joinpath(p,"Rd30nm","relaxed.ovf"))
        ]

        if !isempty(candidates)
            saved = last(sort(candidates;by=mtime))
        end
    end

    source_mode = "analytic"

    if isfile(saved)

        ovf = read_ovf(saved)

        @assert all(isapprox.(
            (ovf.xstepsize,ovf.ystepsize,ovf.zstepsize),
            (d,d,h)
        )) "Cell mismatch"

        # Crop the original 400 x 600 relaxed magnetization.
        # Original defect center: (200,200) nm.

        if (ovf.xnodes,ovf.ynodes,ovf.znodes)==(400,600,1)

            old = reshape(Array(ovf.data),3,400,600)

            ix = round(Int,(200e-9-x0)/d)
            iy = round(Int,(200e-9-y0)/d)

            mcut = vec(
                old[:,ix+1:ix+Nx,iy+1:iy+Ny]
            )

            init_m0(sim,mcut;norm=false)

            source_mode = "cropped_400x600"

            println(
                "Cropped old OVF: x=",ix+1,":",ix+Nx,
                ", y=",iy+1,":",iy+Ny
            )

        elseif (ovf.xnodes,ovf.ynodes,ovf.znodes)==(Nx,Ny,1)

            init_m0(sim,ovf.data;norm=false)
            source_mode = "same_mesh"

        else

            error(
                "Unsupported OVF mesh: " *
                "$(ovf.xnodes) x $(ovf.ynodes) x $(ovf.znodes)"
            )

        end

        println("Loaded: ",saved)

    else

        init_m0(sim,m0)

    end

    # Relax again on the smaller periodic mesh.

    relax(
        sim;
        max_steps=20000,
        stopping_dmdt=0.01,
        save_m_every=-1
    )

    m = Array(sim.spin)
    x,y,r,Q,R = observe(m)

    @assert isfinite(r) &&
            r<1e-9 &&
            abs(Q-Qref)<0.2 &&
            R>0 "Invalid initial state"

    @printf(
        "Initial: Q=%.6f, R=%.3f nm, r=%.3f nm\n",
        Q,R*1e9,r*1e9
    )

    save_ovf(sim,joinpath(out,"relaxed"))
    save_vtk(sim,joinpath(out,"relaxed"))

    open(joinpath(out,"parameters.txt"),"w") do io

        for (k,v) in pairs((
            ;Nx,Ny,d,h,x0,y0,Ms,A,D,K0,Keff,
            beta,P,kappa,Rd,eta,Qref,dt,resc,
            vtk_every,saved,source_mode
        ))
            println(io,"$k = $v")
        end

        println(io,"eta_logged = fourth-order periodic central differences, normalized by 4pi*abs(Q); eta_mean_2nd uses second-order differences")
        println(io,"eta_feedback = fixed original eta, not dynamic")
        println(io,"pbc = xy")
        println(io,"temperature = 0 K")
        println(io,"explicit_demag = false")
        println(io,"MicroMagnetic = $(pkgversion(MicroMagnetic))")
        println(io,"J_A_m2 = current during preceding interval; at t=0 initial current")
        println(io,"feedback = +Jmax if x+switch_slope*y<=0, otherwise -Jmax")

        for (name,alpha,Jmax,Tmax) in cases
            println(io,"$name: alpha=$alpha, Jmax=$Jmax, Tmax=$Tmax")
        end
    end

    return m
end

function run_case(mstart,name,alpha,Jmax,Tmax)

    dir = joinpath(out,name)
    vtkdir = joinpath(dir,"vtk")
    mkpath(vtkdir)

    switch_slope =
        Qref*(alpha-beta)*eta /
        (Qref^2+alpha*beta*eta^2)

    @printf(
        "\n===== %s: alpha=%.4f, Jmax=%.3e, Tmax=%.0f ns =====\n",
        name,alpha,Jmax,Tmax*1e9
    )

    @printf(
        "Switching line: x + %.8f*y = 0\n",
        switch_slope
    )

    # Independent LLG simulation with the same initial state.

    sim = make_sim(joinpath(dir,"llg"))
    set_driver(sim;driver="LLG",alpha=alpha)

    current = Ref(Jmax)

    add_stt(
        sim;
        model=:zhang_li,
        Ms=Ms,P=P,xi=beta,
        J=(1e12,0.0,0.0),
        ft=t->current[]/1e12
    )

    m = copy(mstart)
    J = Jmax

    MicroMagnetic.reset_integrator!(sim.driver.integrator)
    init_m0(sim,m;norm=false)

    x,y,r,Q,R = observe(m)

    Q0 = Q
    E0 = energies(sim,m,0.0)

    t = 0.0
    rmax = r
    status = "time_limit"
    first_escape = NaN
    nsw = 0
    segment_start = 0

    open(joinpath(dir,"trajectory.csv"),"w") do io

        open(joinpath(dir,"switches.csv"),"w") do sw

            println(
                io,
                "t_ns,J_A_m2,x_nm,y_nm,r_nm," *
                "vx_m_s,vy_m_s,v_m_s,Q,R_nm," *
                "Etotal_meV,Eex_meV,Edmi_meV,Eanis_meV," *
                "Edef_meV,V_meV,dEdef_meV,dEhom_meV," *
                "eta_xx,eta_yy,eta_xy,eta_mean,eta_mean_2nd"
            )

            println(io,join((
                0.0,J,x*1e9,y*1e9,r*1e9,
                0.0,0.0,0.0,Q,R*1e9,
                E0...,0.0,0.0,0.0,dynamic_eta(m,Q)...
            ),','))

            println(
                sw,
                "t_ns,J_old_A_m2,J_new_A_m2,x_nm,y_nm,r_nm"
            )

            println(sw,join((
                0.0,0.0,J,x*1e9,y*1e9,r*1e9
            ),','))

            flush(io)
            flush(sw)

            for n in 1:round(Int,Tmax/dt)

                # Position feedback

                if n>1

                    Jnew = x+switch_slope*y<=0 ? Jmax : -Jmax

                    if Jnew != J

                        nsw += 1

                        println(sw,join((
                            t*1e9,J,Jnew,
                            x*1e9,y*1e9,r*1e9
                        ),','))

                        flush(sw)

                        @printf(
                            "Switch %d: t=%.3f ns, J=%+.3e, r=%.3f nm\n",
                            nsw,t*1e9,Jnew,r*1e9
                        )

                        J = Jnew
                        current[] = J

                        # Reset BEFORE restoring magnetization.

                        MicroMagnetic.reset_integrator!(
                            sim.driver.integrator
                        )

                        init_m0(sim,m;norm=false)

                        segment_start = n-1

                    end
                end

                # LLG integration

                local_t = (n-segment_start)*dt

                run_until(sim,local_t;save_data=false)

                if !sim.driver.integrator.succeed ||
                   sim.driver.integrator.t<local_t-1e-15

                    status = "integration_failed"
                    break

                end

                t = n*dt
                copyto!(m,sim.spin)

                xold,yold = x,y
                x,y,r,Q,R = observe(m)

                vx = wrap(x-xold,Lx)/dt
                vy = wrap(y-yold,Ly)/dt

                E = energies(sim,m,local_t)
                V,dp = E[1]-E0[1],E[5]-E0[5]

                println(io,join((
                    t*1e9,J,
                    x*1e9,y*1e9,r*1e9,
                    vx,vy,hypot(vx,vy),
                    Q,R*1e9,E...,V,dp,V-dp,dynamic_eta(m,Q)...
                ),','))

                # Topology check

                if !isfinite(r) ||
                   !isfinite(Q) ||
                   abs(Q-Q0)>0.2 ||
                   R==0

                    status = "topology_changed"

                    @printf(
                        "Topology changed: t=%.3f ns, Q=%.6f, R=%.3f nm\n",
                        t*1e9,Q,R*1e9
                    )

                    break
                end

                rmax = max(rmax,r)

                # Console every 1 ns

                if n==1 || n%20==0

                    @printf(
                        "t=%.2f ns, J=%+.3e, x=%.3f nm, y=%.3f nm, r=%.3f nm, Q=%.6f, V=%.3f meV\n",
                        t*1e9,J,x*1e9,y*1e9,r*1e9,Q,V
                    )

                    flush(io)
                end

                # VTK every 100 ns

                if n%vtk_every==0

                    save_vtk(
                        sim,
                        joinpath(
                            vtkdir,
                            @sprintf(
                                "m_%09dps",
                                round(Int,t*1e12)
                            )
                        )
                    )

                end

                # Escape criterion

                if r>=resc

                    status = "escaped"
                    first_escape = t*1e9
                    break

                end

                if abs(x)+R>Lx/2-10e-9 ||
                   abs(y)+R>Ly/2-10e-9

                    status = "boundary"
                    break

                end

            end
        end
    end

    if status!="integration_failed"

        save_vtk(sim,joinpath(vtkdir,"final"))
        save_ovf(sim,joinpath(dir,"final"))

    end

    @printf(
        "%s: %s, t=%.3f ns, rmax=%.3f nm, switches=%d\n",
        name,status,t*1e9,rmax*1e9,nsw
    )

    return (
        name,alpha,Jmax,Tmax*1e9,
        switch_slope,status,
        t*1e9,first_escape,rmax*1e9,nsw,
        x*1e9,y*1e9,r*1e9,Q
    )
end

function main()

    m = initial_state()

    open(joinpath(out,"summary.csv"),"w") do io

        println(
            io,
            "case,alpha,Jmax_A_m2,Tmax_ns," *
            "switch_slope,status,t_end_ns," *
            "t_first_80nm_ns,rmax_nm,n_switches," *
            "x_final_nm,y_final_nm,r_final_nm,Q_final"
        )

        for (name,alpha,Jmax,Tmax) in cases

            result = run_case(m,name,alpha,Jmax,Tmax)

            println(io,join(result,','))
            flush(io)

        end
    end

    println("Saved in: ",out)
end

main()