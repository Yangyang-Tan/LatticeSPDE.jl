using LatticeSPDE, CUDA, Random, Statistics, StochasticDiffEq, Test
using LatticeSPDE: Conserved, NonConserved, cube, fields_global!, lattice_global!, philox,
    philox_keys, site_links, site_links_z
using LatticeSPDE: SOSRA_A21, SOSRA_A31, SOSRA_A32, SOSRA_ALPHA1, SOSRA_ALPHA2, SOSRA_ALPHA3,
    SOSRA_B21, SOSRA_B31_B32, SOSRA_INV_SQRT3

const SEED = UInt64(20261203)
const KEYS = philox_keys(SEED % UInt32, (SEED >> 32) % UInt32)
const AMP = sqrt(2.0f0)
const DT = 0.002f0

# Distance of two runs in Float32 eps of the field scale.
roundoff(a, b) = maximum(abs, a .- b) / (eps(Float32) * maximum(abs, b))
relative(a, b) = maximum(abs, a .- b) / maximum(abs, b)
run!(u, n, drift; step0=0) = lattice_sosra!(u, n, drift; dt=DT, noise_amplitude=AMP, seed=SEED, step0)
fused(u0, n, drift) = Array(run!(CuArray(u0), n, drift))

# ---- Drifts. D is a static parameter, so Val(D) is a constant in the kernels.

@inline centre(φ, i, ::Val{1}) = φ(i, 0)
@inline centre(φ, i, ::Val{2}) = φ(i, 0, 0)
@inline centre(φ, i, ::Val{3}) = φ(i, 0, 0, 0)
@inline neighbours(φ, i, ::Val{1}) = (φ(i, -1), φ(i, 1))
@inline neighbours(φ, i, ::Val{2}) = (φ(i, -1, 0), φ(i, 1, 0), φ(i, 0, -1), φ(i, 0, 1))
@inline neighbours(φ, i, ::Val{3}) = (
    φ(i, -1, 0, 0), φ(i, 1, 0, 0), φ(i, 0, -1, 0), φ(i, 0, 1, 0), φ(i, 0, 0, -1), φ(i, 0, 0, 1),
)
@inline second(φ, i, ::Val{1}) = (φ(i, -2), φ(i, 2))
@inline second(φ, i, ::Val{2}) = (φ(i, -2, 0), φ(i, 2, 0), φ(i, 0, -2), φ(i, 0, 2))
@inline second(φ, i, ::Val{3}) = (
    φ(i, -2, 0, 0), φ(i, 2, 0, 0), φ(i, 0, -2, 0), φ(i, 0, 2, 0), φ(i, 0, 0, -2), φ(i, 0, 0, 2),
)
@inline diagonals(φ, i, ::Val{1}) = ()
@inline diagonals(φ, i, ::Val{2}) = (φ(i, -1, -1), φ(i, -1, 1), φ(i, 1, -1), φ(i, 1, 1))
@inline diagonals(φ, i, ::Val{3}) = (
    φ(i, -1, -1, 0), φ(i, -1, 1, 0), φ(i, 1, -1, 0), φ(i, 1, 1, 0),
    φ(i, -1, 0, -1), φ(i, -1, 0, 1), φ(i, 1, 0, -1), φ(i, 1, 0, 1),
    φ(i, 0, -1, -1), φ(i, 0, -1, 1), φ(i, 0, 1, -1), φ(i, 0, 1, 1),
)

# Local force -dF/dφ of F = Σ [(∇φ)²/2 + r φ²/2 + u φ⁴/4] and its lattice
# Laplacian. Δ² has weights 4D² + 2D, -4D, 2 and 1 on the centre, the nearest
# neighbours, the diagonals and the second neighbours.
@inline function relax(φ, p, dims::Val{D}) where D
    r, u = p
    a = centre(φ, 1, dims)
    return sum(neighbours(φ, 1, dims)) - 2 * D * a - r * a - u * cube(a)
end

@inline function diffuse(φ, p, dims::Val{D}) where D
    r, u = p
    a = centre(φ, 1, dims)
    near = neighbours(φ, 1, dims)
    biharmonic = (4 * D * D + 2 * D) * a - 4 * D * sum(near) + 2 * sum(diagonals(φ, 1, dims); init=0.0f0) + sum(second(φ, 1, dims))
    return -biharmonic + r * (sum(near) - 2 * D * a) + u * (sum(cube, near) - 2 * D * cube(a))
end

# Model C, a non-conserved order parameter coupled to a conserved density, with
# F = Σ [(∇φ1)²/2 + r φ1²/2 + u φ1⁴/4 + φ2²/2 + g φ2 φ1²].
@inline function model_c(φ, p, dims::Val{D}) where D
    r, u, g = p
    a = centre(φ, 1, dims)
    b = centre(φ, 2, dims)
    near = neighbours(φ, 1, dims)
    f1 = sum(near) - 2 * D * a - r * a - u * cube(a) - 2 * g * b * a
    f2 = sum(neighbours(φ, 2, dims)) - 2 * D * b + g * (sum(x -> x * x, near) - 2 * D * a * a)
    return f1, f2
end

# O(3) Model A, dφ_a/dt = Δφ_a - (r + u |φ|²) φ_a.
@inline function model_o3(φ, p, dims::Val{D}) where D
    r, u = p
    a = (centre(φ, 1, dims), centre(φ, 2, dims), centre(φ, 3, dims))
    m = r + u * (a[1] * a[1] + a[2] * a[2] + a[3] * a[3])
    return ntuple(i -> sum(neighbours(φ, i, dims)) - 2 * D * a[i] - m * a[i], Val(3))
end

# One field, with the site of the single-field kernels wrapped for the functions above.
single(f, dims::Val{1}) = (φ, p) -> f((i, dx) -> φ(dx), p, dims)
single(f, dims::Val{2}) = (φ, p) -> f((i, dx, dy) -> φ(dx, dy), p, dims)
single(f, dims::Val{3}) = (φ, p) -> f((i, dx, dy, dz) -> φ(dx, dy, dz), p, dims)
coupled(f, dims) = (φ, p) -> f(φ, p, dims)
one_field(f, dims) = (φ, p) -> (f(φ, p, dims),)

# ---- SOSRA on the host for one configuration u0 of shape (L, ..., N), with the
# Philox noise of the kernels. first is the 0-based global index of its first value.
function host_sosra(u0, first, nsteps, f, p, noise)
    L = size(u0, 1)
    D = ndims(u0) - 1
    N = size(u0, D + 1)
    V = L^D
    u = copy(u0)
    sites = CartesianIndices(ntuple(i -> L, D))
    lin = LinearIndices(sites)
    behind(I, μ) = CartesianIndex(ntuple(i -> ifelse(i == μ, mod1(I[i] - 1, L), I[i]), D))
    site(v, I) = (i, d...) -> v[CartesianIndex(ntuple(k -> mod1(I[k] + d[k], L), D)), i]
    function link(i, I, μ, step)
        l = (first + (i - 1) * V + lin[I] - 1) % UInt32
        if μ == 3
            return site_links_z(l, step, KEYS)
        end
        wx, wy, zx, zy = site_links(l, step, KEYS)
        if μ == 1
            return wx, zx
        end
        return wy, zy
    end
    drift(v) = reshape(stack([collect(f(site(v, I), p)) for I in sites]; dims=1), size(v))
    for s in 0:nsteps-1
        step = UInt32(s)
        dw = similar(u)
        dz = similar(u)
        for i in 1:N, I in sites
            w, z = link(i, I, 1, step)
            if noise[i] isa Conserved
                w, z = 0.0f0, 0.0f0
                for μ in 1:D
                    here = link(i, I, μ, step)
                    there = link(i, behind(I, μ), μ, step)
                    w = w + here[1] - there[1]
                    z = z + here[2] - there[2]
                end
            end
            dw[I, i] = sqrt(DT) * w
            dz[I, i] = sqrt(DT) * z
        end
        q = 0.5f0 .* AMP .* (dw .+ SOSRA_INV_SQRT3 .* dz)
        k1 = drift(u)
        h01 = u .+ DT .* SOSRA_A21 .* k1 .+ SOSRA_B21 .* q
        h02 = u .+ DT .* SOSRA_A31 .* k1 .+ SOSRA_B31_B32 .* q
        partial = u .+ DT .* SOSRA_ALPHA1 .* k1 .+ AMP .* dw
        k2 = drift(h01)
        partial .+= DT .* SOSRA_ALPHA2 .* k2
        h02 .+= DT .* SOSRA_A32 .* k2
        k3 = drift(h02)
        u = partial .+ DT .* SOSRA_ALPHA3 .* k3
    end
    return u
end

# Checks shared by every case. u0 has the ensemble as its last index and, for
# coupled fields, the field before it. host is the drift in coupled form.
function check(u0, drift, host, noise, in_global; hosted=true)
    D = ndims(u0) - 1 - (drift.noise isa Tuple)
    E = size(u0, ndims(u0))
    v = fused(u0, 20, drift)
    two = run!(run!(CuArray(u0), 8, drift), 12, drift; step0=8)
    @test Array(two) == v
    @test roundoff(v, Array(in_global(CuArray(u0), 20, drift; dt=DT, noise_amplitude=AMP, seed=SEED))) <= 16
    last = selectdim(u0, ndims(u0), E)
    if hosted
        ref = host_sosra(reshape(Array(last), ntuple(i -> size(u0, 1), D)..., length(noise)), (E - 1) * length(last), 20, host, drift.p, noise)
        @test relative(vec(selectdim(v, ndims(u0), E)), vec(ref)) < 2.0f-5
    end
    sol = solve(lattice_problem(drift, u0, (0.0f0, 20 * DT), AMP), LatticeSOSRA(); dt=DT, seed=SEED)
    @test Array(sol.u[end]) == v
    # A conserved field keeps its sum over the lattice.
    fields = reshape(v .- u0, :, length(noise), E)
    for (i, n) in enumerate(noise)
        if n isa Conserved
            @test maximum(abs, sum(Float64.(fields[:, i, :]); dims=1)) / size(fields, 1) < 1.0e-6
        end
    end
    return nothing
end

@testset "LatticeSPDE" begin
    @testset "Philox4x32-10 known answers" begin
        # Random123 kat_vectors, (counter..., key...) => output.
        for (input, expected) in (
            (0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000) =>
                (0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8),
            (0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff) =>
                (0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd),
            (0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344, 0xa4093822, 0x299f31d0) =>
                (0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1),
        )
            @test philox(input[1:4]..., philox_keys(input[5], input[6])) == expected
        end
    end

    if CUDA.functional()
        p4 = (-0.5f0, 1.0f0)
        @testset "one field in $(D)D, L=$L" for (D, sizes) in (
            (1, ((64, 512), (1024, 5), (16384, 2), (65536, 2))),
            (2, ((16, 8), (32, 8), (64, 8), (128, 4), (256, 2), (512, 2))),
            (3, ((16, 5), (32, 3), (64, 1))),
        ), (L, E) in sizes
            dims = Val(D)
            Random.seed!(L + E)
            u0 = 0.5f0 * randn(Float32, ntuple(i -> L, D)..., E)
            for (f, noise) in ((relax, NonConserved()), (diffuse, Conserved()))
                drift = SiteDrift(single(f, dims), p4, noise)
                check(u0, drift, one_field(f, dims), (noise,), lattice_global!; hosted=L^D <= 16384)
            end
        end

        @testset "2D structs" begin
            Random.seed!(7)
            u0 = 0.5f0 * randn(Float32, 64, 64, 8)
            for drift in (ModelA(; κ=0.34034f0, λ=1.0f0), ModelB(; κ=0.34034f0, λ=1.0f0), KPZ(; ν=1.0f0, λ=4.0f0))
                plain = SiteDrift((φ, p) -> p(φ), drift, LatticeSPDE.noise_structure(drift))
                @test fused(u0, 50, plain) == fused(u0, 50, drift)
                @test roundoff(fused(u0, 50, drift), Array(lattice_global!(CuArray(u0), 50, drift; dt=DT, noise_amplitude=AMP, seed=SEED))) <= 16
                if LatticeSPDE.cluster_limit() >= 4
                    split = Array(lattice_sosra!(CuArray(u0), 50, drift; dt=DT, noise_amplitude=AMP, seed=SEED, clusters=4))
                    @test roundoff(split, fused(u0, 50, drift)) <= 16
                end
            end
        end

        @testset "coupled fields in $(D)D, L=$L" for (D, L, E) in (
            (1, 64, 8), (1, 1024, 3), (1, 16384, 1), (2, 16, 4), (2, 64, 2), (2, 128, 1), (3, 16, 2), (3, 32, 1),
        )
            dims = Val(D)
            for (f, p, noise) in (
                (model_c, (-0.5f0, 1.0f0, 0.3f0), (NonConserved(), Conserved())),
                (model_o3, p4, (NonConserved(), NonConserved(), NonConserved())),
            )
                Random.seed!(L + E)
                u0 = 0.5f0 * randn(Float32, ntuple(i -> L, D)..., length(noise), E)
                check(u0, SiteDrift(coupled(f, dims), p, noise), coupled(f, dims), noise, fields_global!; hosted=L^D <= 16384)
            end
        end

        @testset "one field through the coupled-field kernels, $(D)D" for (D, L) in ((1, 1024), (2, 64), (3, 16))
            dims = Val(D)
            Random.seed!(L)
            u0 = 0.5f0 * randn(Float32, ntuple(i -> L, D)..., 4)
            wrapped = fused(reshape(u0, ntuple(i -> L, D)..., 1, 4), 20, SiteDrift(one_field(relax, dims), p4, (NonConserved(),)))
            @test roundoff(vec(wrapped), vec(fused(u0, 20, SiteDrift(single(relax, dims), p4, NonConserved())))) <= 16
        end

        # The free field has the Gaussian equilibrium <|φ_k|²> = T / (r + k̂²),
        # for conserved dynamics on the modes k ≠ 0. This fixes the amplitude
        # of both noises against the drift in every dimension.
        @testset "free-field equilibrium in $(D)D" for (D, E) in ((1, 16384), (2, 1024), (3, 64))
            dims = Val(D)
            L = 16
            r = 1.0f0
            k2 = [4 * sin(π * n / L)^2 for n in 0:L-1]
            modes = vec([sum(k2[collect(I.I)]) for I in CartesianIndices(ntuple(i -> L, D))])
            for (f, noise, exact) in (
                (relax, NonConserved(), sum(1 ./ (r .+ modes)) / L^D),
                (diffuse, Conserved(), sum(1 ./ (r .+ modes[2:end])) / L^D),
            )
                u = CUDA.zeros(Float32, ntuple(i -> L, D)..., E)
                lattice_sosra!(u, 16000, SiteDrift(single(f, dims), (r, 0.0f0), noise); dt=0.005f0, noise_amplitude=AMP, seed=SEED)
                @test isapprox(mean(abs2, Array(u)), exact; rtol=0.02)
            end
        end

        @testset "solve" begin
            Random.seed!(11)
            u0 = 0.5f0 * randn(Float32, 64, 64, 8)
            drift = ModelB(; κ=0.34034f0, λ=1.0f0)
            prob = lattice_problem(drift, u0, (0.0f0, 0.2f0), AMP)
            sol = solve(prob, LatticeSOSRA(); dt=DT, seed=SEED)
            saved = solve(prob, LatticeSOSRA(); dt=DT, seed=SEED, saveat=0.05f0)
            @test Array(saved.u[end]) == Array(sol.u[end])
            @test length(saved.u) == 4
            generic = solve(
                lattice_problem(ModelA(; κ=0.34034f0, λ=1.0f0), u0, (0.0f0, 0.2f0), AMP), SOSRA();
                dt=DT, adaptive=false, save_everystep=false,
            )
            @test all(isfinite, Array(generic.u[end]))
        end
    else
        @info "No functional CUDA device, the kernel tests are skipped."
    end
end
