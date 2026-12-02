# ---- Fused SOSRA on chip in 3D. Thread (x, y, b) owns R planes of the pencil
# at (x, y) and marches along z. Shared memory is laid out by march step as in
# 1D, row r of column t, with two image rows below and above the R rows of a
# column for the z neighbours. A lateral neighbour is another column of the same
# row. Its column offset is fixed for a thread, wrapped at the lattice edge and
# held in registers, so there is no halo in x and y and no image to write there.
# The 125 values of a radius-2 neighbourhood do not fit the registers, so the
# drift reads its neighbours from shared memory, one load each.
# L=16 fits one block as two segments of 8 planes per pencil, which write their
# first and last two planes into each other's image rows. L=32 takes a cluster
# of 4 blocks of 8 planes, which copy their image rows from the neighbouring
# blocks at the barrier. Larger lattices keep their fields in global memory.
# Of the conserved noise the z links ride along the march and the x links come
# from the neighbouring lane. The y links of the site below are drawn again,
# three Philox calls per site against five in global memory.
# The stages are unrolled four planes at a time. Unrolled over all 8 planes the
# three Philox calls of 8 sites are in flight at once and spill, which took the
# conserved 25-point drift from 325 to 600 us per step at 2^24 sites and L=16.
# Unrolled less, the row tests of the stores stay in the loop, and the 7-point
# drift with white noise goes from 113 to 120 us (98 us fully unrolled).

struct CubeSite{F}
    f::F
    jp::Int32
    xo::NTuple{5, Int32}
    yo::NTuple{5, Int32}
    T::Int32
end

@inline (φ::CubeSite)(dx, dy, dz) =
    @inbounds φ.f[φ.jp + φ.xo[dx + 3] + φ.yo[dy + 3] + Int32(dz) * φ.T]

# A cluster block stores its own planes only.
@inline function cube_store!(f, jp, v, r, R, up, down, cluster)
    @inbounds f[jp] = v
    return nothing
end

@inline function cube_store!(f, jp, v, r, R, up, down, ::Val{1})
    @inbounds begin
        f[jp] = v
        if r < Int32(2)
            f[jp + up] = v
        end
        if r >= R - Int32(2)
            f[jp + down] = v
        end
    end
    return nothing
end

@inline cube_barrier!(f, T, R, tid, rank, ::Val{1}) = sync_threads()

# Rows 0, 1 take the last two planes of the block below, rows R+2, R+3 the
# first two planes of the block above.
@inline function cube_barrier!(f, T, R, tid, rank, ::Val{C}) where C
    cluster_arrive()
    cluster_wait()
    below = CuDistributedSharedArray(f, (rank + Int32(C - 1)) % Int32(C) + Int32(1))
    above = CuDistributedSharedArray(f, (rank + Int32(1)) % Int32(C) + Int32(1))
    @inbounds begin
        f[tid] = below[R * T + tid]
        f[T + tid] = below[(R + Int32(1)) * T + tid]
        f[(R + Int32(2)) * T + tid] = above[2 * T + tid]
        f[(R + Int32(3)) * T + tid] = above[3 * T + tid]
    end
    sync_threads()
    return nothing
end

@inline cube_carry(::NonConserved, behind, step, keys) = nothing
@inline cube_carry(::Conserved, behind, step, keys) = site_links_z(behind % UInt32, step, keys)

@inline function cube_noise(::NonConserved, carry, site, below, step, keys, sqrt_dt, left)
    w, _, z, _ = site_links(site % UInt32, step, keys)
    return sqrt_dt * w, sqrt_dt * z, carry
end

@inline function cube_noise(::Conserved, carry, site, below, step, keys, sqrt_dt, left)
    wx, wy, zx, zy = site_links(site % UInt32, step, keys)
    wz, zz = site_links_z(site % UInt32, step, keys)
    wx_left = shfl_sync(FULL_MASK, wx, left)
    zx_left = shfl_sync(FULL_MASK, zx, left)
    _, wy_below, _, zy_below = site_links(below % UInt32, step, keys)
    dw = sqrt_dt * (wx - wx_left + wy - wy_below + wz - carry[1])
    dz = sqrt_dt * (zx - zx_left + zy - zy_below + zz - carry[2])
    return dw, dz, (wz, zz)
end

function cube_onchip_kernel!(
    u, p, nsteps, step0, keys, sqrt_dt, dt, noise_amplitude,
    drift, noise, ::Val{L}, ::Val{S}, cluster::Val{C},
) where {L, S, C}
    mask = Int32(L - 1)
    W = Int32(L * L)
    T = W * Int32(S)
    R = Int32(L ÷ (S * C))
    tid = threadIdx().x
    t = tid - Int32(1)
    c = t & (W - Int32(1))
    b = t ÷ W
    x = c & mask
    y = c ÷ Int32(L)
    block = blockIdx().x - Int32(1)
    # The C blocks of a cluster are consecutive in the grid.
    rank = block % Int32(C)
    offset = (block ÷ Int32(C)) * Int32(L * L * L)
    z0 = (rank * Int32(S) + b) * R
    # 0-based global index of the first site of the segment and of the site
    # behind it in z.
    site0 = offset + z0 * W + c
    behind = offset + ((z0 - Int32(1)) & mask) * W + c
    xo = (
        ((x - Int32(2)) & mask) - x, ((x - Int32(1)) & mask) - x, Int32(0),
        ((x + Int32(1)) & mask) - x, ((x + Int32(2)) & mask) - x,
    )
    yo = (
        (((y - Int32(2)) & mask) - y) * Int32(L), (((y - Int32(1)) & mask) - y) * Int32(L), Int32(0),
        (((y + Int32(1)) & mask) - y) * Int32(L), (((y + Int32(2)) & mask) - y) * Int32(L),
    )
    # A warp covers one row of x at L=32 and two at L=16. The left neighbour of
    # a site is a lane of the same row.
    lane = t & Int32(31)
    left = ((lane & ~mask) | ((lane - Int32(1)) & mask)) + Int32(1)
    # Columns of the segments before and after this one on the pencil.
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

    @inbounds begin
        us = CuDynamicSharedArray(Float32, padded)
        h01 = CuDynamicSharedArray(Float32, padded, 4 * padded)
        h02 = CuDynamicSharedArray(Float32, padded, 8 * padded)
        @unroll 8 for r in Int32(0):R-Int32(1)
            cube_store!(us, jp0 + r * T, u[site0 + r * W + Int32(1)], r, R, up, down, cluster)
        end
        cube_barrier!(us, T, R, tid, rank, cluster)
        for s in Int32(0):nsteps-Int32(1)
            step = (step0 + s) % UInt32
            carry = cube_carry(noise, behind, step, keys)
            @unroll 4 for r in Int32(0):R-Int32(1)
                jp = jp0 + r * T
                site = site0 + r * W
                dw, dz, carry = cube_noise(noise, carry, site, site + yo[2], step, keys, sqrt_dt, left)
                q = 0.5f0 * noise_amplitude * (dw + SOSRA_INV_SQRT3 * dz)
                k1 = drift(CubeSite(us, jp, xo, yo, T))
                old_u = us[jp]
                cube_store!(h01, jp, old_u + dt * SOSRA_A21 * k1 + SOSRA_B21 * q, r, R, up, down, cluster)
                h02[jp] = old_u + dt * SOSRA_A31 * k1 + SOSRA_B31_B32 * q
                p[site + Int32(1)] = old_u + dt * SOSRA_ALPHA1 * k1 + noise_amplitude * dw
            end
            cube_barrier!(h01, T, R, tid, rank, cluster)
            @unroll 4 for r in Int32(0):R-Int32(1)
                jp = jp0 + r * T
                k2 = drift(CubeSite(h01, jp, xo, yo, T))
                us[jp] = p[site0 + r * W + Int32(1)] + dt * SOSRA_ALPHA2 * k2
                cube_store!(h02, jp, h02[jp] + dt * SOSRA_A32 * k2, r, R, up, down, cluster)
            end
            cube_barrier!(h02, T, R, tid, rank, cluster)
            @unroll 4 for r in Int32(0):R-Int32(1)
                jp = jp0 + r * T
                k3 = drift(CubeSite(h02, jp, xo, yo, T))
                cube_store!(us, jp, us[jp] + dt * SOSRA_ALPHA3 * k3, r, R, up, down, cluster)
            end
            cube_barrier!(us, T, R, tid, rank, cluster)
        end
        @unroll 8 for r in Int32(0):R-Int32(1)
            u[site0 + r * W + Int32(1)] = us[jp0 + r * T]
        end
    end
    # Neighbours may still be reading this block's shared memory.
    if C > 1
        cluster_arrive()
        cluster_wait()
    end
    return nothing
end

function cube_onchip!(u, nsteps, drift; dt, noise_amplitude, seed, step0=0)
    dt = Float32(dt)
    L = size(u, 1)
    S = 2
    C = 1
    if L == 32
        S = 1
        C = 4
    end
    T = L * L * S
    keys = philox_keys(seed % UInt32, (seed >> 32) % UInt32)
    shmem = 12 * (L ÷ (S * C) + 4) * T
    args = (
        u, similar(u), Int32(nsteps), Int32(step0), keys, sqrt(dt), dt,
        Float32(noise_amplitude), drift, noise_structure(drift), Val(L), Val(S), Val(C),
    )
    kernel = @cuda launch=false maxregs=64 cube_onchip_kernel!(args...)
    CUDA.attributes(kernel.fun)[CUDA.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = shmem
    kernel(args...; threads=T, blocks=size(u, 4) * C, clustersize=C, shmem)
    return u
end
