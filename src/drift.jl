# ---- Physics. One callable struct per dynamics. d(φ) is the drift at one site,
# where φ(dx, dy) returns the field at the site shifted by (dx, dy). In 1D the
# drift calls φ(dx) and in 3D φ(dx, dy, dz), on arrays of shape (L, E) and
# (L, L, L, E). The data layout decides how a shift becomes an address, so the
# same physics compiles to masked periodic indexing on a global array and to
# constant offsets on padded shared memory. d(du, u, p, t) fills a whole field,
# so the same struct also serves generic SciML algorithms.

# Mask and shifts that turn a 0-based linear index into coordinates of a
# power-of-two lattice.
@inline function lattice_shifts(::Val{L}) where L
    # L is part of the buffer type, so these become constants in each kernel.
    shift = Int32(trailing_zeros(L))
    return Int32(L - 1), shift, shift + shift
end

@inline function plane_geometry(linear, lattice)
    mask, shift, plane_shift = lattice_shifts(lattice)
    linear0 = linear - Int32(1)
    x0 = linear0 & mask
    y0 = (linear0 >> shift) & mask
    ensemble0 = linear0 >> plane_shift
    base = ensemble0 << plane_shift
    row = base + (y0 << shift)
    return x0, y0, base, row
end

@inline cube(x) = x * x * x

# Couplings of the phi^4 action and the noise amplitude sqrt(2T/γ).
function phi4_coefficients(γ, T, κ, λ)
    γ, T, κ, λ = Float32.((γ, T, κ, λ))
    inv_gamma = 1.0f0 / γ
    two_kappa = 2.0f0 * κ
    m02 = 2.0f0 * (1.0f0 - 2.0f0 * λ) - 8.0f0 * κ
    c3 = 4.0f0 * λ
    noise_amplitude = sqrt(2.0f0 * T * inv_gamma)
    return two_kappa, m02, c3, inv_gamma, noise_amplitude
end

abstract type LatticeDrift end

# phi^4 action S = sum_x [-2κ sum_μ φ_x φ_{x+μ} + φ_x² + λ(φ_x² - 1)²], so
# dS/dφ = -2κΔφ + m02 φ + 4λφ³ with m02 = 2(1 - 2λ) - 8κ.

# Model A, dφ/dt = -(dS/dφ)/γ + noise.
struct ModelA <: LatticeDrift
    two_kappa::Float32
    m02::Float32
    c3::Float32
    inv_gamma::Float32
end

# Model B, dφ/dt = Δ(dS/dφ)/γ + noise.
struct ModelB <: LatticeDrift
    two_kappa::Float32
    m02::Float32
    c3::Float32
    inv_gamma::Float32
end

function phi4_drift(D, κ, λ, γ)
    two_kappa, m02, c3, inv_gamma, _ = phi4_coefficients(γ, 1, κ, λ)
    return D(two_kappa, m02, c3, inv_gamma)
end
ModelA(; κ, λ, γ=1.0f0) = phi4_drift(ModelA, κ, λ, γ)
ModelB(; κ, λ, γ=1.0f0) = phi4_drift(ModelB, κ, λ, γ)

@inline function (d::ModelA)(φ)
    center = φ(0, 0)
    nearest_sum = φ(-1, 0) + φ(1, 0) + φ(0, -1) + φ(0, 1)
    return -d.inv_gamma * (
        d.two_kappa * (4 * center - nearest_sum) +
        d.m02 * center +
        d.c3 * cube(center)
    )
end

@inline function (d::ModelB)(φ)
    center = φ(0, 0)
    left = φ(-1, 0)
    right = φ(1, 0)
    down = φ(0, -1)
    up = φ(0, 1)
    nearest_sum = left + right + down + up
    diagonal_sum = φ(-1, -1) + φ(-1, 1) + φ(1, -1) + φ(1, 1)
    second_neighbor_sum = φ(-2, 0) + φ(2, 0) + φ(0, -2) + φ(0, 2)
    minus_biharmonic =
        -20 * center + 8 * nearest_sum - 2 * diagonal_sum - second_neighbor_sum
    laplacian_phi = nearest_sum - 4 * center
    laplacian_phi3 =
        cube(left) + cube(right) + cube(down) +
        cube(up) - 4 * cube(center)
    return d.inv_gamma * (
        d.two_kappa * minus_biharmonic +
        d.m02 * laplacian_phi +
        d.c3 * laplacian_phi3
    )
end

# KPZ, dh/dt = ν∇²h + (λ/2)(∇h)² + noise. (∇h)² takes the Lam–Shin form, the
# mean of the three products of the forward and backward differences, which
# keeps the discrete 1D steady state Gaussian and stops the blow-up of the
# central-difference square.
struct KPZ <: LatticeDrift
    nu::Float32
    half_lambda::Float32
end

KPZ(; ν, λ) = KPZ(Float32(ν), Float32(λ) / 2)

@inline function (d::KPZ)(h)
    center = h(0, 0)
    right = h(1, 0) - center
    left = center - h(-1, 0)
    up = h(0, 1) - center
    down = center - h(0, -1)
    laplacian = right - left + up - down
    gradient2 = (right * right + right * left + left * left + up * up + up * down + down * down) / 3
    return d.nu * laplacian + d.half_lambda * gradient2
end

# A drift from a plain function. f(φ, p) is the drift at one site, with φ and
# the return value as in the methods above. The kernels call f itself, so it may
# hold any code a GPU kernel runs, sin or a branch on the field included, and
# the boundary condition stays with the layout. A Float64 parameter or constant
# promotes the kernel arithmetic, so p holds Float32. For coupled fields noise
# is a tuple with one entry per field, f returns one value per field and φ
# takes the field as its first argument.
struct SiteDrift{F, P, N} <: LatticeDrift
    f::F
    p::P
    noise::N
end

@inline (d::SiteDrift)(φ) = @inline d.f(φ, d.p)
