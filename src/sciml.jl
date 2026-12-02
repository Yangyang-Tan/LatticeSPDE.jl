# ---- SciML.

# Conserved noise for generic SciML algorithms in 2D, the lattice divergence of
# link noise drawn with cuRAND.
function conserved_noise_kernel!(out, xi_x, xi_y)
    n = size(out, 1)
    id = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = blockDim().x * gridDim().x
    indices = CartesianIndices(out)

    @inbounds for linear in id:stride:length(out)
        x, y, ensemble = Tuple(indices[linear])
        xm1 = mod1(x - 1, n)
        ym1 = mod1(y - 1, n)
        out[x, y, ensemble] =
            xi_x[x, y, ensemble] - xi_x[xm1, y, ensemble] +
            xi_y[x, y, ensemble] - xi_y[x, ym1, ensemble]
    end
    return nothing
end

function launch_conserved_noise!(out, xi_x, xi_y)
    threads = 640
    blocks = min(cld(length(out), threads), grid_blocks())
    @cuda threads=threads blocks=blocks conserved_noise_kernel!(out, xi_x, xi_y)
    return nothing
end

function conserved_noise_dist!(rand_vec, W, dt, u, p, t, rng)
    noise_work, xi_x, xi_y, gpu_rng = p
    # DiffEqNoiseProcess's generic GPU fallback deliberately ignores `rng`.
    # The problem therefore owns an explicitly seeded Philox generator in p.
    Random.randn!(gpu_rng, xi_x)
    Random.randn!(gpu_rng, xi_y)
    CUDA.@sync launch_conserved_noise!(noise_work, xi_x, xi_y)
    CUDA.@sync @. rand_vec = sqrt(abs(dt)) * noise_work
    return nothing
end

function conserved_noise_bridge!(rand_vec, W, W0, Wh, q, h, u, p, t, rng)
    noise_work, xi_x, xi_y, gpu_rng = p
    Random.randn!(gpu_rng, xi_x)
    Random.randn!(gpu_rng, xi_y)
    CUDA.@sync launch_conserved_noise!(noise_work, xi_x, xi_y)
    CUDA.@sync @. rand_vec = sqrt((1 - q) * q * abs(h)) * noise_work + q * Wh
    return nothing
end

function conserved_noise_process(t0, template; seed=rand(UInt64))
    # SOSRA requires both the Wiener increment W and its auxiliary integral Z.
    # Keep a copyable CPU RNG for NoiseProcess's own bookkeeping.  Actual
    # CuArray draws use the problem-owned Philox generator in p.
    rng = Random.Xoshiro(UInt64(seed))
    return NoiseProcess{true}(
        t0,
        zero(template),
        zero(template),
        conserved_noise_dist!,
        conserved_noise_bridge!;
        save_everystep=false,
        rng,
    )
end


# Additive noise rate, sqrt(2T/γ) for the phi^4 dynamics above. Conserved noise
# in 1D and 3D exists in the fused kernels only. A generic SciML algorithm would
# run such a problem with white noise, so g stops it.
struct NoiseRate
    amplitude::Float32
    generic::Bool
end

function (g::NoiseRate)(du, u, p, t)
    @assert g.generic "conserved noise in 1D and 3D runs with LatticeSOSRA() only"
    return fill!(du, g.amplitude)
end

generic_noise(::NonConserved, u, tspan, seed) = (nothing, nothing, true)

# Coupled fields have no generic conserved NoiseProcess.
generic_noise(noise::Tuple, u, tspan, seed) = (nothing, nothing, all(n -> n isa NonConserved, noise))

# The link-divergence NoiseProcess keeps its Philox state in p, so its seed is
# fixed here and not by solve. It is written for 2D.
function generic_noise(::Conserved, u, tspan, seed)
    if ndims(u) != 3
        return nothing, nothing, false
    end
    rng = CUDA.cuRAND.LibraryRNG(CUDA.cuRAND.CURAND_RNG_PSEUDO_PHILOX4_32_10)
    Random.seed!(rng, seed)
    p = (similar(u), similar(u), similar(u), rng)
    return p, conserved_noise_process(tspan[1], u; seed), true
end

# One problem for LatticeSOSRA() and for any generic SciML SDE algorithm. The
# shape of u0 is (L, E), (L, L, E) or (L, L, L, E).
function lattice_problem(drift, u0, tspan, noise_amplitude; seed=rand(UInt64))
    u = CuArray{Float32}(u0)
    tspan = Float32.(tspan)
    p, noise, generic = generic_noise(noise_structure(drift), u, tspan, UInt64(seed))
    return SDEProblem{true}(drift, NoiseRate(noise_amplitude, generic), u, tspan, p; noise)
end

struct LatticeSOSRA <: SciMLBase.AbstractSDEAlgorithm end

SciMLBase.isadaptive(::LatticeSOSRA) = false
SciMLBase.alg_order(::LatticeSOSRA) = 2 // 1
SciMLBase.requires_additive_noise(::LatticeSOSRA) = true
SciMLBase.allowscallback(::LatticeSOSRA) = false
SciMLBase.alg_interpretation(::LatticeSOSRA) =
    SciMLBase.AlgorithmInterpretation.Ito

# The physics comes from prob.f.f, so a drift the kernel cannot inline stops at
# the type assertion instead of being replaced by a hard-coded model.
function SciMLBase.__solve(
    prob::SciMLBase.SDEProblem,
    alg::LatticeSOSRA;
    dt, saveat=(), save_start=false, seed=rand(UInt64), verbose=nothing,
)
    drift = prob.f.f::LatticeDrift
    noise_amplitude = (prob.g::NoiseRate).amplitude
    total_steps, dt = step_count(prob.tspan, dt)
    schedule = save_schedule(
        prob.tspan, dt, saveat, total_steps, total_steps,
    )
    seed = UInt64(seed)
    u = copy(prob.u0)
    ts = eltype(prob.tspan)[]
    us = typeof(u)[]
    if save_start
        push!(ts, prob.tspan[1])
        push!(us, copy(prob.u0))
    end
    previous = 0
    for (step, time) in schedule
        lattice_sosra!(
            u, step - previous, drift;
            dt, noise_amplitude, seed, step0=previous,
        )
        push!(ts, time)
        push!(us, step == total_steps ? u : copy(u))
        previous = step
    end
    CUDA.synchronize()

    stats = SciMLBase.DEStats(0)
    stats.nf = 3 * total_steps
    stats.naccept = total_steps
    return SciMLBase.build_solution(
        prob, alg, ts, us;
        W=nothing,
        dense=false,
        interp=SciMLBase.ConstantInterpolation(ts, us),
        calculate_error=false,
        timeseries_errors=false,
        retcode=SciMLBase.ReturnCode.Success,
        stats=stats,
        seed=seed,
    )
end
