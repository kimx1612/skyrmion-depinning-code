using MicroMagnetic, CUDA, LinearAlgebra, Printf, Dates

set_backend("cuda")
set_precision(Float64)

const Nx, Ny = 400, 600
const d, h = 1e-9, 1e-9
const Lx, Ly = Nx*d, Ny*d
const x0, y0 = 200e-9, 200e-9
const Ms, A, D, K0 = 5.8e5, 15e-12, 3.5e-3, 8e5
const Keff = K0 - mu_0*Ms^2/2
const alpha, beta, P = 0.05, 0.03, 0.5
const kappa, Rd = 0.05, 30
const J, dt, Tmax = 5.5e11, 50e-12, 50e-9
const dt_vtk = 1e-9
const resc = 150e-9
const previous = "pinning_20261201_195002"
const oldout = !isempty(ARGS) ? abspath(ARGS[1]) :
    isdir(joinpath(@__DIR__,previous)) ? joinpath(@__DIR__,previous) : abspath(previous)
const out = joinpath(@__DIR__, "pinning_Rd30_coarse_" * Dates.format(now(),"yyyymmdd_HHMMSS"))
const dir = joinpath(out,"Rd30nm")
mkpath(dir)
println("Output directory: ",out)

const mesh = FDMesh(nx=Nx,ny=Ny,nz=1,dx=d,dy=d,dz=h,pbc="xy")
wrap(x,L) = mod(x+L/2,L)-L/2
const X = [wrap((i-0.5)*d-x0,Lx) for i in 1:Nx]
const Y = [wrap((j-0.5)*d-y0,Ly) for j in 1:Ny]
const r2 = [x^2+y^2 for x in X,y in Y]
const phaseX = cis.(2pi.*X./Lx)
const phaseY = cis.(2pi.*Y./Ly)
const qbuf = zeros(Nx*Ny)

function m0(i,j,k,dx,dy,dz)
    x,y = X[i],Y[j]
    r = hypot(x,y)
    r == 0 && return (0.0,0.0,-1.0)
    theta = 2atan(exp((15e-9-r)/5e-9))
    return (-sin(theta)*x/r,-sin(theta)*y/r,cos(theta))
end

function observe(m)
    MicroMagnetic.compute_skyrmion_number(qbuf,m,mesh)
    Q = sum(qbuf)
    R = sqrt(count(z->z<0,@view(m[3:3:end]))*d^2/pi)
    abs(Q)<0.5 && return NaN,NaN,NaN,Q,R
    q = reshape(qbuf,Nx,Ny)
    x = Lx/(2pi)*angle(dot(vec(sum(q,dims=2)),phaseX)/Q)
    y = Ly/(2pi)*angle(dot(vec(sum(q,dims=1)),phaseY)/Q)
    return x,y,hypot(x,y),Q,R
end

function energies(sim,m,t,dK)
    MicroMagnetic.compute_system_energy(sim,sim.spin,t)
    ex = sum(sim.interactions[1].energy)
    dm = sum(sim.interactions[2].energy)
    an = sum(sim.interactions[3].energy)
    defect = d^2*h*sum(dK[i]*(1-m[3i]^2) for i in eachindex(dK))
    return ex+dm+an,ex,dm,an,0.0,defect
end

function static_state(rd,seed)
    folder = joinpath(out,"Rd$(rd)nm")
    mkpath(folder)
    dK = rd==0 ? zeros(Nx,Ny) : -kappa*K0.*exp.(-r2./(rd*1e-9)^2)
    sim = Sim(mesh;driver="SD",name=joinpath(folder,"relax"))
    set_Ms(sim,Ms)
    add_exch(sim,A)
    add_dmi(sim,D;type="interfacial")
    add_anis(sim,vec(Keff.+dK);axis=(0,0,1))
    saved = joinpath(oldout,"Rd$(rd)nm","relaxed.ovf")
    if isfile(saved)
        ovf = read_ovf(saved)
        @assert (ovf.xnodes,ovf.ynodes,ovf.znodes)==(Nx,Ny,1) "Mesh mismatch"
        init_m0(sim,ovf.data;norm=false)
        println("Loaded: ",saved)
    else
        println("No saved state; relaxing Rd=$rd nm")
        init_m0(sim,seed)
        relax(sim;max_steps=20000,stopping_dmdt=0.01,save_m_every=-1)
    end
    m = Array(sim.spin)
    x,y,r,Q,R = observe(m)
    @assert isfinite(r) && abs(Q+1)<0.2 && R>0 "Invalid skyrmion"
    @printf("Rd=%d nm, Q=%.6f, R=%.3f nm, r0=%.3f nm\n",rd,Q,R*1e9,r*1e9)
    save_ovf(sim,joinpath(folder,"relaxed"))
    save_vtk(sim,joinpath(folder,"relaxed"))
    open(joinpath(folder,"relaxed.csv"),"w") do io
        println(io,"x_nm,y_nm,r_nm,Q,R_nm,Etotal_J,Eex_J,Edmi_J,Eanis_J,Edemag_J,Edef_J")
        println(io,join((x*1e9,y*1e9,r*1e9,Q,R*1e9,energies(sim,m,0.0,dK)...),','))
    end
    return sim,m,dK
end

function main()
    open(joinpath(out,"parameters.txt"),"w") do io
        for (k,v) in pairs((;Nx,Ny,d,h,x0,y0,Ms,A,D,K0,Keff,alpha,beta,P,kappa,Rd,J,dt,dt_vtk,Tmax,resc,oldout))
            println(io,"$k = $v")
        end
        println(io,"temperature = 0 K\npbc = xy\nexplicit_demag = false\neffective_anisotropy = true")
        println(io,"MicroMagnetic = $(pkgversion(MicroMagnetic))")
    end

    # Reuse the two relaxed states from the previous run, if available.
    _,free,_ = static_state(0,m0)
    seed = vec(circshift(reshape(free,3,Nx,Ny),(0,2,0)))
    sim,m,dK = static_state(Rd,seed)

    # Rigid potential, with the same reference as the old rigid.csv.
    println("Calculating rigid potential...")
    w = reshape(1 .- free[3:3:end].^2,Nx,Ny)
    er = d^2*h*dot(dK,w)
    open(joinpath(dir,"rigid.csv"),"w") do io
        println(io,"shift_nm,Edef_J,Vrigid_J")
        for s in 0:150
            e = d^2*h*dot(dK,circshift(w,(s,0)))
            println(io,"$(s*d*1e9),$e,$(e-er)")
        end
    end

    println("Rigid data saved: ",joinpath(dir,"rigid.csv"))

    # Constant-current escape, no bisection.
    println("Extracting dynamic energy at J=$J A/m^2")
    set_driver(sim;driver="LLG",alpha=alpha)
    add_stt(sim;model=:zhang_li,Ms=Ms,P=P,xi=beta,J=(J,0.0,0.0))
    MicroMagnetic.reset_integrator!(sim.driver.integrator)
    init_m0(sim,m;norm=false)
    x,y,r,Q,R = observe(m)
    Q0 = Q
    E0 = energies(sim,m,0.0,dK)
    status = "undetermined"
    t = 0.0
    vtkdir = joinpath(dir,"vtk")
    mkpath(vtkdir)
    header = "J_A_m2,t_ns,x_nm,y_nm,r_nm,vx_m_s,vy_m_s,v_m_s,Q,R_nm,Etotal_J,Eex_J,Edmi_J,Eanis_J,Edemag_J,Edef_J,V_J,dEdef_J,dEhom_J"
    open(joinpath(dir,"dynamic.csv"),"w") do io
        println(io,header)
        for n in 0:round(Int,Tmax/dt)
            if n>0
                run_until(sim,n*dt;save_data=false)
                if !sim.driver.integrator.succeed || sim.driver.integrator.t<n*dt-1e-15
                    status = "integration_failed"
                    break
                end
            end
            t = n*dt
            copyto!(m,sim.spin)
            xold,yold = x,y
            x,y,r,Q,R = observe(m)
            vx = n==0 ? 0.0 : wrap(x-xold,Lx)/dt
            vy = n==0 ? 0.0 : wrap(y-yold,Ly)/dt
            E = energies(sim,m,t,dK)
            V, dp = E[1]-E0[1], E[6]-E0[6]
            println(io,join((J,t*1e9,x*1e9,y*1e9,r*1e9,vx,vy,hypot(vx,vy),Q,R*1e9,E...,V,dp,V-dp),','))
            flush(io)
            if n%round(Int,dt_vtk/dt)==0
                save_vtk(sim,joinpath(vtkdir,@sprintf("m_%09dps",round(Int,t*1e12))))
            end
            if n%round(Int,1e-9/dt)==0
                @printf("t=%.3f ns, r=%.3f nm, V=%.5e J\n",t*1e9,r*1e9,V)
            end
            if !isfinite(r) || !isfinite(Q) || abs(Q-Q0)>0.2 || R==0
                status = "topology_changed"
                break
            elseif abs(x)+R>Lx/2-10e-9 || abs(y)+R>Ly/2-10e-9
                status = "boundary"
                break
            elseif r>=resc
                status = "escaped"
                break
            end
        end
    end
    if status!="integration_failed"
        save_ovf(sim,joinpath(dir,"final"))
        save_vtk(sim,joinpath(vtkdir,"final"))
    end
    open(joinpath(dir,"dynamic_result.csv"),"w") do io
        println(io,"J_A_m2,t_ns,r_nm,status")
        println(io,join((J,t*1e9,r*1e9,status),','))
    end
    println("Status: ",status)
    println("Results saved in: ",out)

    # Use the existing Python fitting/plotting script, if installed alongside this file.
    plotter = joinpath(@__DIR__,"fit_potential.py")
    python = Sys.which("python3")
    if python !== nothing && isfile(plotter)
        if !success(`$python $plotter $out`)
            println("Plotting failed; CSV files have already been saved.")
        end
    end
end

main()
