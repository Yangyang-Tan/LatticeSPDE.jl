# ---- Layouts. A site of a field together with the rule that turns a shift
# into an index.

# Periodic lattices of L^D sites stored one after another, the global array of
# shape (L, E), (L, L, E) or (L, L, L, E). φ takes D shifts, φ(dx), φ(dx, dy)
# or φ(dx, dy, dz), so the drift function fixes the dimension it is written for.
struct PeriodicSite{A, L, D}
    u::A
    x0::NTuple{D, Int32}
    base::Int32
end

@inline function PeriodicSite(u::AbstractArray{<:Any, 2}, linear, lattice::Val{L}) where L
    mask, _, _ = lattice_shifts(lattice)
    linear0 = linear - Int32(1)
    x0 = linear0 & mask
    return PeriodicSite{typeof(u), L, 1}(u, (x0,), linear0 - x0)
end

@inline function PeriodicSite(u::AbstractArray{<:Any, 3}, linear, lattice::Val{L}) where L
    x0, y0, base, _ = plane_geometry(linear, lattice)
    return PeriodicSite{typeof(u), L, 2}(u, (x0, y0), base)
end

@inline function PeriodicSite(u::AbstractArray{<:Any, 4}, linear, lattice::Val{L}) where L
    mask, shift, plane_shift = lattice_shifts(lattice)
    linear0 = linear - Int32(1)
    x0 = linear0 & mask
    y0 = (linear0 >> shift) & mask
    z0 = (linear0 >> plane_shift) & mask
    base = (linear0 >> (plane_shift + shift)) << (plane_shift + shift)
    return PeriodicSite{typeof(u), L, 3}(u, (x0, y0, z0), base)
end

@inline function (φ::PeriodicSite{A, L, 1})(dx) where {A, L}
    x = (φ.x0[1] + Int32(dx)) & Int32(L - 1)
    return @inbounds φ.u[φ.base + x + Int32(1)]
end

@inline function (φ::PeriodicSite{A, L, 2})(dx, dy) where {A, L}
    mask, shift, _ = lattice_shifts(Val(L))
    x = (φ.x0[1] + Int32(dx)) & mask
    y = (φ.x0[2] + Int32(dy)) & mask
    return @inbounds φ.u[φ.base + (y << shift) + x + Int32(1)]
end

@inline function (φ::PeriodicSite{A, L, 3})(dx, dy, dz) where {A, L}
    mask, shift, plane_shift = lattice_shifts(Val(L))
    x = (φ.x0[1] + Int32(dx)) & mask
    y = (φ.x0[2] + Int32(dy)) & mask
    z = (φ.x0[3] + Int32(dz)) & mask
    return @inbounds φ.u[φ.base + (z << plane_shift) + (y << shift) + x + Int32(1)]
end

# A 5x5 window of the field in registers, rows dy = -2..2 of columns dx = -2..2,
# so drifts of stencil radius up to 2 run on it unchanged.
struct WindowSite{W}
    w::W
end

@inline (φ::WindowSite)(dx, dy) = @inbounds φ.w[dy + 3][dx + 3]

@inline window_row(f, jp) = @inbounds (
    f[jp - Int32(2)], f[jp - Int32(1)], f[jp], f[jp + Int32(1)], f[jp + Int32(2)],
)

# Rows dy = -2..1 of the first site of a column march with row stride s.
@inline window_start(f, jp, s) = (
    window_row(f, jp - 2s), window_row(f, jp - s), window_row(f, jp), window_row(f, jp + s),
)

# One step up the column loads only row dy = 2. The drift reads the rest from
# registers, 5 shared-memory loads per site for any radius-2 stencil.
@inline function window_step(w4, f, jp, s)
    w = (w4[1], w4[2], w4[3], w4[4], window_row(f, jp + 2s))
    return WindowSite(w), (w[2], w[3], w[4], w[5])
end

# Unrolling turns the sliding window into renamed registers and lets the
# compiler reuse values across rows, such as the cube of a field value.
macro unroll(n, loop)
    push!(loop.args[2].args, Expr(:loopinfo, (Symbol("llvm.loop.unroll.count"), n)))
    return esc(loop)
end

# Stores a site of a padded field together with its periodic images in the
# two-cell halo, so a field is complete at the barrier that ends its stage.
# xo and yo are the offsets of the images, zero away from the edges. Only the
# lanes of edge columns take the x branch.
@inline function store!(f, jp, v, xo, yo)
    @inbounds begin
        f[jp] = v
        if xo != Int32(0)
            f[jp + xo] = v
        end
        if yo != Int32(0)
            f[jp + yo] = v
            if xo != Int32(0)
                f[jp + xo + yo] = v
            end
        end
    end
    return nothing
end

function pointwise_drift_kernel!(du, u, drift, lattice, n)
    id = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = blockDim().x * gridDim().x
    @inbounds for linear in id:stride:n
        du[linear] = drift(PeriodicSite(u, linear, lattice))
    end
    return nothing
end

function (d::LatticeDrift)(du, u, p, t)
    @cuda threads=1024 blocks=min(cld(length(u), 1024), grid_blocks()) pointwise_drift_kernel!(
        du, u, d, Val(size(u, 1)), Int32(length(u)),
    )
    return nothing
end
