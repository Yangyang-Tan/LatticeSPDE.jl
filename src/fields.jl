# ---- Several coupled fields. The drift is a SiteDrift whose noise is a tuple,
# one noise structure per field, and whose function returns one value per field.
# φ(i, dx), φ(i, dx, dy) or φ(i, dx, dy, dz) is field i at the shifted site. The
# array has the fields as its last lattice index, (L, n, E), (L, L, n, E) or
# (L, L, L, n, E), so every field of a configuration is a lattice of its own in
# storage. The Philox counter of a value is its index in the array, which gives
# every field its own noise.

# Global array. s is the 0-based site of the lattice and base the 0-based index
# of field 1 of the configuration.
struct FieldsSite{A, L, D}
    u::A
    x0::NTuple{D, Int32}
    base::Int32
end

@inline FieldsSite(u, s, base, ::Val{L}, ::Val{1}) where L =
    FieldsSite{typeof(u), L, 1}(u, (s,), base)

@inline function FieldsSite(u, s, base, lattice::Val{L}, ::Val{2}) where L
    mask, shift, _ = lattice_shifts(lattice)
    return FieldsSite{typeof(u), L, 2}(u, (s & mask, s >> shift), base)
end

@inline function FieldsSite(u, s, base, lattice::Val{L}, ::Val{3}) where L
    mask, shift, plane_shift = lattice_shifts(lattice)
    return FieldsSite{typeof(u), L, 3}(u, (s & mask, (s >> shift) & mask, s >> plane_shift), base)
end

@inline function (φ::FieldsSite{A, L, 1})(i, dx) where {A, L}
    mask, shift, _ = lattice_shifts(Val(L))
    x = (φ.x0[1] + Int32(dx)) & mask
    return @inbounds φ.u[φ.base + (Int32(i - 1) << shift) + x + Int32(1)]
end

@inline function (φ::FieldsSite{A, L, 2})(i, dx, dy) where {A, L}
    mask, shift, plane_shift = lattice_shifts(Val(L))
    x = (φ.x0[1] + Int32(dx)) & mask
    y = (φ.x0[2] + Int32(dy)) & mask
    return @inbounds φ.u[φ.base + (Int32(i - 1) << plane_shift) + (y << shift) + x + Int32(1)]
end

@inline function (φ::FieldsSite{A, L, 3})(i, dx, dy, dz) where {A, L}
    mask, shift, plane_shift = lattice_shifts(Val(L))
    x = (φ.x0[1] + Int32(dx)) & mask
    y = (φ.x0[2] + Int32(dy)) & mask
    z = (φ.x0[3] + Int32(dz)) & mask
    field = Int32(i - 1) << (plane_shift + shift)
    return @inbounds φ.u[φ.base + field + (z << plane_shift) + (y << shift) + x + Int32(1)]
end

# Site s of configuration e and the 1-based index of its value of field 1, for
# the k-th of the E L^D sites.
@inline function fields_geometry(k, fields, ::Val{L}, ::Val{D}) where {L, D}
    vshift = Int32(D * trailing_zeros(L))
    V = Int32(1) << vshift
    s = (k - Int32(1)) & (V - Int32(1))
    base = ((k - Int32(1)) >> vshift) * fields * V
    return s, base, V
end

# The fields differ in their noise structure, so the tuple is walked by
# recursion, which keeps every call concrete.
@inline fields_update1!(::Tuple{}, i, k1, linear, V, c, h01, h02, p, u) = nothing

@inline function fields_update1!(noise::Tuple, i, k1, linear, V, c, h01, h02, p, u)
    @inbounds begin
        dw, dz = pointwise_noise(first(noise), linear, c.step, c.keys, c.sqrt_dt, c.lattice, c.dims)
        q = 0.5f0 * c.noise_amplitude * (dw + SOSRA_INV_SQRT3 * dz)
        old_u = u[linear]
        h01[linear] = old_u + c.dt * SOSRA_A21 * k1[i] + SOSRA_B21 * q
        h02[linear] = old_u + c.dt * SOSRA_A31 * k1[i] + SOSRA_B31_B32 * q
        p[linear] = old_u + c.dt * SOSRA_ALPHA1 * k1[i] + c.noise_amplitude * dw
    end
    return fields_update1!(Base.tail(noise), i + Int32(1), k1, linear + V, V, c, h01, h02, p, u)
end

function fields_stage1!(
    h01, h02, p, u, step, keys, sqrt_dt, dt, noise_amplitude,
    drift, noise, lattice, dims, sites,
)
    id = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = blockDim().x * gridDim().x
    c = (; step, keys, sqrt_dt, dt, noise_amplitude, lattice, dims)
    for k in id:stride:sites
        s, base, V = fields_geometry(k, Int32(length(noise)), lattice, dims)
        k1 = drift(FieldsSite(u, s, base, lattice, dims))
        fields_update1!(noise, Int32(1), k1, base + s + Int32(1), V, c, h01, h02, p, u)
    end
    return nothing
end

function fields_stage2!(h02, p, h01, dt, drift, lattice, dims, ::Val{N}, sites) where N
    id = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = blockDim().x * gridDim().x
    @inbounds for k in id:stride:sites
        s, base, V = fields_geometry(k, Int32(N), lattice, dims)
        k2 = drift(FieldsSite(h01, s, base, lattice, dims))
        for i in Int32(1):Int32(N)
            linear = base + (i - Int32(1)) * V + s + Int32(1)
            p[linear] = p[linear] + dt * SOSRA_ALPHA2 * k2[i]
            h02[linear] = h02[linear] + dt * SOSRA_A32 * k2[i]
        end
    end
    return nothing
end

function fields_stage3!(u, p, h02, dt, drift, lattice, dims, ::Val{N}, sites) where N
    id = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = blockDim().x * gridDim().x
    @inbounds for k in id:stride:sites
        s, base, V = fields_geometry(k, Int32(N), lattice, dims)
        k3 = drift(FieldsSite(h02, s, base, lattice, dims))
        for i in Int32(1):Int32(N)
            linear = base + (i - Int32(1)) * V + s + Int32(1)
            u[linear] = p[linear] + dt * SOSRA_ALPHA3 * k3[i]
        end
    end
    return nothing
end

function fields_drift_kernel!(du, u, drift, lattice, dims, ::Val{N}, sites) where N
    id = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = blockDim().x * gridDim().x
    @inbounds for k in id:stride:sites
        s, base, V = fields_geometry(k, Int32(N), lattice, dims)
        f = drift(FieldsSite(u, s, base, lattice, dims))
        for i in Int32(1):Int32(N)
            du[base + (i - Int32(1)) * V + s + Int32(1)] = f[i]
        end
    end
    return nothing
end

# Lattice dimension, number of fields and number of sites of all configurations.
function fields_shape(u)
    D = ndims(u) - 2
    N = size(u, D + 1)
    return D, N, length(u) ÷ N
end

function (d::SiteDrift{F, P, <:Tuple})(du, u, p, t) where {F, P}
    D, N, sites = fields_shape(u)
    @cuda threads=1024 blocks=min(cld(sites, 1024), grid_blocks()) fields_drift_kernel!(
        du, u, d, Val(size(u, 1)), Val(D), Val(N), Int32(sites),
    )
    return nothing
end

function fields_global!(u, nsteps, drift; dt, noise_amplitude, seed, step0=0)
    dt = Float32(dt)
    noise_amplitude = Float32(noise_amplitude)
    D, N, sites = fields_shape(u)
    lattice = Val(size(u, 1))
    keys = philox_keys(seed % UInt32, (seed >> 32) % UInt32)
    noise = noise_structure(drift)
    @assert length(noise) == N "one noise structure per field"
    h01 = similar(u)
    h02 = similar(u)
    p = similar(u)
    threads = 1024
    blocks = min(cld(sites, threads), grid_blocks())
    for s in 0:nsteps-1
        step = (step0 + s) % UInt32
        @cuda threads=threads blocks=blocks fields_stage1!(
            h01, h02, p, u, step, keys, sqrt(dt), dt, noise_amplitude,
            drift, noise, lattice, Val(D), Int32(sites),
        )
        @cuda threads=threads blocks=blocks fields_stage2!(h02, p, h01, dt, drift, lattice, Val(D), Val(N), Int32(sites))
        @cuda threads=threads blocks=blocks fields_stage3!(u, p, h02, dt, drift, lattice, Val(D), Val(N), Int32(sites))
    end
    return u
end

# ---- Coupled fields on chip, one kernel for the three dimensions. The layout
# is that of the 3D kernel. A thread owns R sites of a pencil along the last
# lattice direction, shared memory is ordered by march step with two image rows
# below and above every column, and lateral neighbours are other columns at
# offsets held in registers. Every field has its own copy of this array. The
# drift reads its neighbours from shared memory. A block holds one configuration
# with all its fields, and in 1D as many configurations as fit. Of the conserved
# noise the link along the march rides in registers and the lateral links of the
# neighbours are drawn again. A lattice whose fields do not fit one block keeps
# them in global memory.

struct BlockSite{F, D}
    f::F
    jp::Int32
    xo::NTuple{5, Int32}
    yo::NTuple{5, Int32}
    T::Int32
    padded::Int32
end

@inline (φ::BlockSite{F, 1})(i, dx) where F =
    @inbounds φ.f[Int32(i - 1) * φ.padded + φ.jp + Int32(dx) * φ.T]

@inline (φ::BlockSite{F, 2})(i, dx, dy) where F =
    @inbounds φ.f[Int32(i - 1) * φ.padded + φ.jp + φ.xo[dx + 3] + Int32(dy) * φ.T]

@inline (φ::BlockSite{F, 3})(i, dx, dy, dz) where F =
    @inbounds φ.f[Int32(i - 1) * φ.padded + φ.jp + φ.xo[dx + 3] + φ.yo[dy + 3] + Int32(dz) * φ.T]

# The links along the march of the site behind the first site of a segment.
@inline block_carry(::NonConserved, behind, step, keys, dims) = nothing

@inline function block_carry(::Conserved, behind, step, keys, ::Val{1})
    wx, _, zx, _ = site_links(behind % UInt32, step, keys)
    return wx, zx
end

@inline function block_carry(::Conserved, behind, step, keys, ::Val{2})
    _, wy, _, zy = site_links(behind % UInt32, step, keys)
    return wy, zy
end

@inline block_carry(::Conserved, behind, step, keys, ::Val{3}) =
    site_links_z(behind % UInt32, step, keys)

@inline block_carries(::Tuple{}, behind, V, step, keys, dims) = ()

@inline block_carries(noise::Tuple, behind, V, step, keys, dims) = (
    block_carry(first(noise), behind, step, keys, dims),
    block_carries(Base.tail(noise), behind + V, V, step, keys, dims)...,
)

@inline function block_noise(::NonConserved, carry, site, c, dims)
    w, _, z, _ = site_links(site % UInt32, c.step, c.keys)
    return c.sqrt_dt * w, c.sqrt_dt * z, carry
end

@inline function block_noise(::Conserved, carry, site, c, ::Val{1})
    wx, _, zx, _ = site_links(site % UInt32, c.step, c.keys)
    return c.sqrt_dt * (wx - carry[1]), c.sqrt_dt * (zx - carry[2]), (wx, zx)
end

@inline function block_noise(::Conserved, carry, site, c, ::Val{2})
    wx, wy, zx, zy = site_links(site % UInt32, c.step, c.keys)
    wx_left, _, zx_left, _ = site_links((site + c.left) % UInt32, c.step, c.keys)
    dw = c.sqrt_dt * (wx - wx_left + wy - carry[1])
    dz = c.sqrt_dt * (zx - zx_left + zy - carry[2])
    return dw, dz, (wy, zy)
end

@inline function block_noise(::Conserved, carry, site, c, ::Val{3})
    wx, wy, zx, zy = site_links(site % UInt32, c.step, c.keys)
    wz, zz = site_links_z(site % UInt32, c.step, c.keys)
    wx_left, _, zx_left, _ = site_links((site + c.left) % UInt32, c.step, c.keys)
    _, wy_below, _, zy_below = site_links((site + c.below) % UInt32, c.step, c.keys)
    dw = c.sqrt_dt * (wx - wx_left + wy - wy_below + wz - carry[1])
    dz = c.sqrt_dt * (zx - zx_left + zy - zy_below + zz - carry[2])
    return dw, dz, (wz, zz)
end

# Stage 1 of one site for every field. jf, site and pj are the indices of the
# field in shared memory, in the global array (0-based) and in the scratch
# array. Returns the links carried to the next site.
@inline block_stage1!(::Tuple{}, ::Tuple{}, i, k1, jf, site, pj, r, c, us, h01, h02, p) = ()

@inline function block_stage1!(noise::Tuple, carry::Tuple, i, k1, jf, site, pj, r, c, us, h01, h02, p)
    dw, dz, next = block_noise(first(noise), first(carry), site, c, c.dims)
    @inbounds begin
        q = 0.5f0 * c.noise_amplitude * (dw + SOSRA_INV_SQRT3 * dz)
        old_u = us[jf]
        cube_store!(h01, jf, old_u + c.dt * SOSRA_A21 * k1[i] + SOSRA_B21 * q, r, c.R, c.up, c.down, Val(1))
        h02[jf] = old_u + c.dt * SOSRA_A31 * k1[i] + SOSRA_B31_B32 * q
        p[pj] = old_u + c.dt * SOSRA_ALPHA1 * k1[i] + c.noise_amplitude * dw
    end
    return (
        next,
        block_stage1!(
            Base.tail(noise), Base.tail(carry), i + Int32(1), k1,
            jf + c.padded, site + c.V, pj + c.WL, r, c, us, h01, h02, p,
        )...,
    )
end

function fields_onchip_kernel!(
    u, p, configs, nsteps, step0, keys, sqrt_dt, dt, noise_amplitude,
    drift, noise, ::Val{L}, dims::Val{D}, ::Val{Wc}, ::Val{S},
) where {L, D, Wc, S}
    N = Int32(length(noise))
    mask = Int32(L - 1)
    # Pencils of a configuration, columns of a segment, threads, sites of a field.
    P = Int32(L^(D - 1))
    W = P * Int32(Wc)
    T = W * Int32(S)
    R = Int32(L ÷ S)
    V = P * Int32(L)
    WL = W * Int32(L)
    tid = threadIdx().x
    t = tid - Int32(1)
    col = t & (W - Int32(1))
    b = t ÷ W
    pencil = col & (P - Int32(1))
    x = pencil & mask
    y = pencil ÷ Int32(L)
    block = blockIdx().x - Int32(1)
    config = block * Int32(Wc) + col ÷ P
    # The last block of 1D chains may not be full, as in the 1D kernel.
    active = config < configs
    z0 = b * R
    # 0-based global index of field 1 at the first site of the segment and at
    # the site behind it along the march.
    site0 = config * N * V + z0 * P + pencil
    behind = config * N * V + ((z0 - Int32(1)) & mask) * P + pencil
    xo = (
        ((x - Int32(2)) & mask) - x, ((x - Int32(1)) & mask) - x, Int32(0),
        ((x + Int32(1)) & mask) - x, ((x + Int32(2)) & mask) - x,
    )
    yo = (
        (((y - Int32(2)) & mask) - y) * Int32(L), (((y - Int32(1)) & mask) - y) * Int32(L), Int32(0),
        (((y + Int32(1)) & mask) - y) * Int32(L), (((y + Int32(2)) & mask) - y) * Int32(L),
    )
    prev = tid - W
    if b == Int32(0)
        prev = tid + Int32(S - 1) * W
    end
    next = tid + W
    if b == Int32(S - 1)
        next = tid - Int32(S - 1) * W
    end
    up = R * T + prev - tid
    down = next - tid - R * T
    padded = (R + Int32(4)) * T
    jp0 = Int32(2) * T + tid
    # The scratch array is used in the block's own order, field, march step,
    # column, so a warp writes neighbouring words in every dimension.
    p0 = block * Int32(Wc) * N * V + z0 * W + col + Int32(1)

    @inbounds begin
        us = CuDynamicSharedArray(Float32, N * padded)
        h01 = CuDynamicSharedArray(Float32, N * padded, 4 * N * padded)
        h02 = CuDynamicSharedArray(Float32, N * padded, 8 * N * padded)
        for r in Int32(0):R-Int32(1), i in Int32(0):N-Int32(1)
            v = 0.0f0
            if active
                v = u[site0 + i * V + r * P + Int32(1)]
            end
            cube_store!(us, jp0 + r * T + i * padded, v, r, R, up, down, Val(1))
        end
        sync_threads()
        for s in Int32(0):nsteps-Int32(1)
            step = (step0 + s) % UInt32
            c = (;
                step, keys, sqrt_dt, dt, noise_amplitude, dims, R, up, down, padded, V, WL,
                left=xo[2], below=yo[2],
            )
            carry = block_carries(noise, behind, V, step, keys, dims)
            @unroll 4 for r in Int32(0):R-Int32(1)
                jp = jp0 + r * T
                k1 = drift(BlockSite{typeof(us), D}(us, jp, xo, yo, T, padded))
                carry = block_stage1!(
                    noise, carry, Int32(1), k1, jp, site0 + r * P, p0 + r * W, r, c, us, h01, h02, p,
                )
            end
            sync_threads()
            @unroll 4 for r in Int32(0):R-Int32(1)
                jp = jp0 + r * T
                k2 = drift(BlockSite{typeof(h01), D}(h01, jp, xo, yo, T, padded))
                for i in Int32(1):N
                    jf = jp + (i - Int32(1)) * padded
                    us[jf] = p[p0 + r * W + (i - Int32(1)) * WL] + dt * SOSRA_ALPHA2 * k2[i]
                    cube_store!(h02, jf, h02[jf] + dt * SOSRA_A32 * k2[i], r, R, up, down, Val(1))
                end
            end
            sync_threads()
            @unroll 4 for r in Int32(0):R-Int32(1)
                jp = jp0 + r * T
                k3 = drift(BlockSite{typeof(h02), D}(h02, jp, xo, yo, T, padded))
                for i in Int32(1):N
                    jf = jp + (i - Int32(1)) * padded
                    cube_store!(us, jf, us[jf] + dt * SOSRA_ALPHA3 * k3[i], r, R, up, down, Val(1))
                end
            end
            sync_threads()
        end
        if active
            for r in Int32(0):R-Int32(1), i in Int32(0):N-Int32(1)
                u[site0 + i * V + r * P + Int32(1)] = us[jp0 + r * T + i * padded]
            end
        end
    end
    return nothing
end

# Configurations per block and segments per pencil, S = 0 when the fields of one
# configuration do not fit a block. Segments are 16 sites long, 8 in 3D, and
# shorter ones only cost image rows, so S shrinks until the block fits. Only 1D
# has room for several configurations in a block.
function fields_layout(D, L, N, E)
    P = L^(D - 1)
    fits(Wc, S) = P * Wc * S <= 1024 && 12 * N * (L ÷ S + 4) * P * Wc * S <= shmem_limit()
    S = max(1, L ÷ 16)
    if D == 3
        S = max(1, L ÷ 8)
    end
    while S >= 1 && !fits(1, S)
        S ÷= 2
    end
    Wc = 1
    if S > 0 && D == 1
        while fits(2 * Wc, S) && 2 * Wc <= nextpow(2, E)
            Wc *= 2
        end
    end
    return Wc, S
end

function fields_onchip!(u, nsteps, drift; dt, noise_amplitude, seed, step0=0)
    dt = Float32(dt)
    D, N, _ = fields_shape(u)
    L = size(u, 1)
    E = size(u, D + 2)
    noise = noise_structure(drift)
    @assert length(noise) == N "one noise structure per field"
    Wc, S = fields_layout(D, L, N, E)
    if S == 0
        return fields_global!(u, nsteps, drift; dt, noise_amplitude, seed, step0)
    end
    T = L^(D - 1) * Wc * S
    blocks = cld(E, Wc)
    keys = philox_keys(seed % UInt32, (seed >> 32) % UInt32)
    shmem = 12 * N * (L ÷ S + 4) * T
    args = (
        u, CuArray{Float32}(undef, blocks * Wc * (length(u) ÷ E)), Int32(E), Int32(nsteps),
        Int32(step0), keys, sqrt(dt), dt, Float32(noise_amplitude), drift, noise,
        Val(L), Val(D), Val(Wc), Val(S),
    )
    kernel = @cuda launch=false maxregs=64 fields_onchip_kernel!(args...)
    CUDA.attributes(kernel.fun)[CUDA.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = shmem
    kernel(args...; threads=T, blocks, shmem)
    return u
end
