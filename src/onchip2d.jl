# ---- Fused SOSRA on chip in 2D. One block holds one configuration and runs every
# step with u, h01 and h02 in shared memory, so global memory is touched once
# per launch. The partial final state p waits in a global scratch array until
# stage 1 has finished reading the stencil of u, then takes u's place. The p
# slices of the blocks in flight total about 8 MiB and stay in L2.
# The fields carry a two-cell halo, 12 (L+4)^2 bytes, so every neighbour is a
# constant offset. Thread (x, b) owns rows bR..bR+R-1 of column x and marches
# up the column, with 8L threads and R = L/8. A warp covers 32 columns of one
# row, so shared-memory accesses stay conflict free. The march keeps the stencil
# window and the y links of the noise in registers and takes the x links from
# the neighbouring lane, and stores write their halo images directly, so a step
# needs one barrier per stage, 3 instead of 2R + 6 for the row-tile kernel with
# a separate halo pass. Against that kernel the march cut Model B from 352, 331,
# 305 to 235, 226, 239 instructions per site and step at L=32, 64, 128, the
# MIO throttle at L=128 from 1.85 to 0.28 cycles per issue, and the step time
# at 2^24 sites from 218, 219, 243 to 151, 156, 158 us.
# Unrolling the march completely let the compiler start the Philox rounds of
# all sites of a column at once, whose products spilled to local memory. Eight
# rows per unrolled block keep the gain of the unrolled window without spills.
# The unrolled code reuses cubes across rows, which moves some FMA contractions,
# so Model B differs from the row-tile kernel by roundoff.
# A lattice whose fields do not fit one SM is split over a cluster of C blocks
# of L/C rows. The march is the same. One block writes the y images of its own
# rows, a cluster block takes its halo rows from the neighbours at the barrier.

# 8L threads per block, eight strips of the column march. A block holds at most
# 1024 threads, which leaves four strips at L=256.
onchip_threads(L) = min(8L, 1024)

# The barrier that ends a stage. One block has written its halo rows itself.
@inline stage_barrier!(f, rows, S, tid, rank, ::Val{1}) = sync_threads()

# A cluster block copies its halo rows from the blocks below and above through
# distributed shared memory. The cluster barrier guarantees that they have
# finished writing. The copied rows are L+4 wide, so they bring their x images.
@inline function stage_barrier!(f, rows, S, tid, rank, ::Val{C}) where C
    cluster_arrive()
    cluster_wait()
    below = CuDistributedSharedArray(f, (rank + Int32(C - 1)) % Int32(C) + Int32(1))
    above = CuDistributedSharedArray(f, (rank + Int32(1)) % Int32(C) + Int32(1))
    if tid <= 2 * S
        @inbounds f[tid] = below[rows * S + tid]
        @inbounds f[(rows + Int32(2)) * S + tid] = above[2 * S + tid]
    end
    sync_threads()
    return nothing
end

function lattice_onchip_kernel!(
    u, p, nsteps, step0, keys, sqrt_dt, dt, noise_amplitude,
    drift, noise, lattice::Val{L}, cluster::Val{C},
) where {L, C}
    S = Int32(L + 4)
    rows = Int32(L ÷ C)
    strips = Int32(onchip_threads(L) ÷ L)
    R = rows ÷ strips
    padded = (rows + Int32(4)) * S
    tid = threadIdx().x
    lane = (tid - Int32(1)) & Int32(31)
    x = (tid - Int32(1)) & Int32(L - 1)
    b = (tid - Int32(1)) ÷ Int32(L)
    block = blockIdx().x - Int32(1)
    # The C blocks of a cluster are consecutive in the grid.
    rank = block % Int32(C)
    offset = (block ÷ Int32(C)) * Int32(L * L)
    row0 = offset + rank * rows * Int32(L)
    # 0-based global index and padded index of the first site of the column.
    site0 = row0 + b * R * Int32(L) + x
    jp0 = (b * R + Int32(2)) * S + x + Int32(3)
    below = offset + ((rank * rows + b * R - Int32(1)) & Int32(L - 1)) * Int32(L) + x
    xo = Int32(0)
    if x < Int32(2)
        xo = Int32(L)
    elseif x >= Int32(L - 2)
        xo = Int32(-L)
    end
    yo_first = Int32(0)
    if C == 1 && b == Int32(0)
        yo_first = Int32(L) * S
    end
    yo_last = Int32(0)
    if C == 1 && b == strips - Int32(1)
        yo_last = -Int32(L) * S
    end

    @inbounds begin
        us = CuDynamicSharedArray(Float32, padded)
        h01 = CuDynamicSharedArray(Float32, padded, 4 * padded)
        h02 = CuDynamicSharedArray(Float32, padded, 8 * padded)
        nb = Int32(boundary_count(L, L ÷ C))
        bwx = CuDynamicSharedArray(Float32, nb, 12 * padded)
        bzx = CuDynamicSharedArray(Float32, nb, 12 * padded + 4 * nb)
        @unroll 8 for r in Int32(0):R-Int32(1)
            v = u[site0 + r * Int32(L) + Int32(1)]
            store!(us, jp0 + r * S, v, xo, row_image(r, R, yo_first, yo_last))
        end
        boundary_links!(noise, bwx, bzx, row0, step0 % UInt32, keys, tid, rows, lattice)
        stage_barrier!(us, rows, S, tid, rank, cluster)
        for s in Int32(0):nsteps-Int32(1)
            step = (step0 + s) % UInt32
            carry = march_carry(noise, below, step, keys)
            w4 = window_start(us, jp0, S)
            @unroll 8 for r in Int32(0):R-Int32(1)
                jp = jp0 + r * S
                site = site0 + r * Int32(L)
                φ, w4 = window_step(w4, us, jp, S)
                k = (b * R + r) * Int32(L ÷ 32) + (x >> 5) + Int32(1)
                dw, dz, carry = march_noise(
                    noise, carry, site, step, keys, sqrt_dt,
                    (lane, k, bwx, bzx, lattice),
                )
                q = 0.5f0 * noise_amplitude * (dw + SOSRA_INV_SQRT3 * dz)
                k1 = drift(φ)
                old_u = φ(0, 0)
                yo = row_image(r, R, yo_first, yo_last)
                store!(h01, jp, old_u + dt * SOSRA_A21 * k1 + SOSRA_B21 * q, xo, yo)
                h02[jp] = old_u + dt * SOSRA_A31 * k1 + SOSRA_B31_B32 * q
                p[site + Int32(1)] = old_u + dt * SOSRA_ALPHA1 * k1 + noise_amplitude * dw
            end
            stage_barrier!(h01, rows, S, tid, rank, cluster)
            # Stages 2 and 3 read only h01 and h02 stencils, so us can hold p.
            w4 = window_start(h01, jp0, S)
            @unroll 8 for r in Int32(0):R-Int32(1)
                jp = jp0 + r * S
                φ, w4 = window_step(w4, h01, jp, S)
                k2 = drift(φ)
                us[jp] = p[site0 + r * Int32(L) + Int32(1)] + dt * SOSRA_ALPHA2 * k2
                yo = row_image(r, R, yo_first, yo_last)
                store!(h02, jp, h02[jp] + dt * SOSRA_A32 * k2, xo, yo)
            end
            stage_barrier!(h02, rows, S, tid, rank, cluster)
            w4 = window_start(h02, jp0, S)
            @unroll 8 for r in Int32(0):R-Int32(1)
                jp = jp0 + r * S
                φ, w4 = window_step(w4, h02, jp, S)
                k3 = drift(φ)
                yo = row_image(r, R, yo_first, yo_last)
                store!(us, jp, us[jp] + dt * SOSRA_ALPHA3 * k3, xo, yo)
            end
            # The boundary links of the next step, read after the barrier.
            boundary_links!(noise, bwx, bzx, row0, step + UInt32(1), keys, tid, rows, lattice)
            stage_barrier!(us, rows, S, tid, rank, cluster)
        end
        @unroll 8 for r in Int32(0):R-Int32(1)
            u[site0 + r * Int32(L) + Int32(1)] = us[jp0 + r * S]
        end
    end
    # Neighbours may still be reading this block's shared memory.
    if C > 1
        cluster_arrive()
        cluster_wait()
    end
    return nothing
end

# Opt-in shared memory per block of the active device, 227 KiB on a GH200.
shmem_limit() =
    Int(CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN))

# Thread block clusters exist from compute capability 9.0 and hold at most 8
# blocks. A launch with 16 stops with ERROR_INVALID_CLUSTER_SIZE.
function cluster_limit()
    if CUDA.capability(CUDA.device()) >= v"9.0"
        return 8
    end
    return 1
end

# Blocks of a pointwise kernel, two blocks of 1024 threads per SM.
grid_blocks() = 2 * Int(CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT))

# Three padded fields and the boundary links of a block of L/clusters rows.
onchip_shmem(L, clusters) =
    12 * (L ÷ clusters + 4) * (L + 4) + 8 * boundary_count(L, L ÷ clusters)

# Coupled fields, whose drift has a tuple of noise structures, go to their own
# kernels. For one field the dimension follows the shape of u, (L, E),
# (L, L, E) or (L, L, L, E). In 2D one block holds a configuration when its
# shared memory fits, otherwise the smallest cluster whose blocks fit (L=256
# takes 4 blocks of 64 rows). A lattice that needs more blocks than a cluster
# holds (L=512 needs 16) keeps its fields in global memory, as do chains longer
# than chain_limit() and 3D lattices other than L=16 and 32. The 2D march needs
# four rows per thread and a row that fills a warp, so L below 32 also stays in
# global memory.
# The step counter step0 makes a run split into segments bitwise identical to
# one launch.
function lattice_sosra!(
    u, nsteps, drift;
    dt, noise_amplitude, seed, step0=0, clusters=0,
)
    dt = Float32(dt)
    L = size(u, 1)
    # The kernels turn indices into coordinates with masks and shifts.
    @assert ispow2(L) "the lattice size must be a power of two"
    if noise_structure(drift) isa Tuple
        return fields_onchip!(u, nsteps, drift; dt, noise_amplitude, seed, step0)
    end
    if ndims(u) == 2 && L <= chain_limit()
        return chain_onchip!(u, nsteps, drift; dt, noise_amplitude, seed, step0)
    elseif ndims(u) == 4 && (L == 16 || (L == 32 && cluster_limit() >= 4))
        return cube_onchip!(u, nsteps, drift; dt, noise_amplitude, seed, step0)
    elseif ndims(u) != 3 || L < 32
        return lattice_global!(u, nsteps, drift; dt, noise_amplitude, seed, step0)
    end
    keys = philox_keys(seed % UInt32, (seed >> 32) % UInt32)
    if clusters == 0
        clusters = 1
        while onchip_shmem(L, clusters) > shmem_limit()
            clusters *= 2
        end
        if clusters > cluster_limit()
            return lattice_global!(u, nsteps, drift; dt, noise_amplitude, seed, step0)
        end
    end
    shmem = onchip_shmem(L, clusters)
    # 64 registers per thread keep 1024 threads resident per SM, four blocks at
    # L=32, two at L=64, one at L=128. The march holds the stencil window and
    # the noise carry in registers. Capped at 40 for more resident blocks it
    # spilled and was 6 to 8% slower at L=32 and 64.
    maxregs = 64
    args = (
        u, similar(u), Int32(nsteps), Int32(step0), keys, sqrt(dt), dt,
        Float32(noise_amplitude), drift, noise_structure(drift), Val(L), Val(clusters),
    )
    kernel = @cuda launch=false maxregs=maxregs lattice_onchip_kernel!(args...)
    CUDA.attributes(kernel.fun)[CUDA.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = shmem
    kernel(
        args...;
        threads=onchip_threads(L), blocks=size(u, 3) * clusters, clustersize=clusters, shmem,
    )
    return u
end
