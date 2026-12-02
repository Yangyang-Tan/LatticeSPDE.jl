# ---- Fused SOSRA on chip in 1D. A block holds W chains of length L, each cut
# into S segments of R = L/S sites. Thread (c, b) owns segment b of chain c and
# marches along it with a window of five values in registers, so a site costs
# one shared-memory load, and the link behind the site rides along in registers.
# Shared memory is laid out by march step, row r holding step r of every thread.
# The 32 lanes of a warp then touch 32 neighbouring words at every step, which
# keeps the accesses free of bank conflicts for any W. Rows R and R+1 of a
# column are images of the first two sites of the next segment of the chain,
# written by their owner, so the leading value of the window is always two rows
# up. The two values behind the first site are read once from the column of the
# previous segment. The chain closes on itself through these columns, which
# makes it periodic without a halo at its ends.

struct ChainSite{V}
    w::V
end

@inline (φ::ChainSite)(dx) = @inbounds φ.w[dx + 3]

# Window of the first site of a segment, the shifts -2..1.
@inline chain_start(f, tid, T, R, prev) = @inbounds (
    f[(R - Int32(2)) * T + prev], f[(R - Int32(1)) * T + prev], f[tid], f[T + tid],
)

@inline function chain_step(w4, f, jp, T)
    w = (w4[1], w4[2], w4[3], w4[4], @inbounds f[jp + 2T])
    return ChainSite(w), (w[2], w[3], w[4], w[5])
end

# Stores a site and, for the first two sites of a segment, its image above the
# previous segment.
@inline function chain_store!(f, jp, v, r, image)
    @inbounds begin
        f[jp] = v
        if r < Int32(2)
            f[jp + image] = v
        end
    end
    return nothing
end

@inline chain_carry(::NonConserved, behind, step, keys) = nothing

@inline function chain_carry(::Conserved, behind, step, keys)
    wx, _, zx, _ = site_links(behind % UInt32, step, keys)
    return wx, zx
end

@inline function chain_noise(::NonConserved, carry, site, step, keys, sqrt_dt)
    w, _, z, _ = site_links(site % UInt32, step, keys)
    return sqrt_dt * w, sqrt_dt * z, carry
end

@inline function chain_noise(::Conserved, carry, site, step, keys, sqrt_dt)
    wx, _, zx, _ = site_links(site % UInt32, step, keys)
    return sqrt_dt * (wx - carry[1]), sqrt_dt * (zx - carry[2]), (wx, zx)
end

function chain_onchip_kernel!(
    u, p, chains, nsteps, step0, keys, sqrt_dt, dt, noise_amplitude,
    drift, noise, ::Val{L}, ::Val{W}, ::Val{S},
) where {L, W, S}
    T = Int32(W * S)
    R = Int32(L ÷ S)
    tid = threadIdx().x
    t = tid - Int32(1)
    c = t & Int32(W - 1)
    b = t ÷ Int32(W)
    block = blockIdx().x - Int32(1)
    # The last block may hold fewer than W chains. The threads of the missing
    # ones run on zeros and leave global memory alone.
    active = block * Int32(W) + c < chains
    # 0-based global index of the first site of the chain and of the segment.
    chain0 = (block * Int32(W) + c) * Int32(L)
    site0 = chain0 + b * R
    behind = chain0 + ((b * R - Int32(1)) & Int32(L - 1))
    # Columns of the segments before and after this one on the chain.
    prev = tid - Int32(W)
    if b == Int32(0)
        prev = tid + Int32((S - 1) * W)
    end
    image = R * T + prev - tid
    # The partial final state waits in global scratch in the block's own row
    # order, so a warp writes neighbouring words.
    p0 = block * Int32(W * L) + tid
    padded = (R + Int32(2)) * T

    @inbounds begin
        us = CuDynamicSharedArray(Float32, padded)
        h01 = CuDynamicSharedArray(Float32, padded, 4 * padded)
        h02 = CuDynamicSharedArray(Float32, padded, 8 * padded)
        @unroll 8 for r in Int32(0):R-Int32(1)
            v = 0.0f0
            if active
                v = u[site0 + r + Int32(1)]
            end
            chain_store!(us, r * T + tid, v, r, image)
        end
        sync_threads()
        for s in Int32(0):nsteps-Int32(1)
            step = (step0 + s) % UInt32
            carry = chain_carry(noise, behind, step, keys)
            w4 = chain_start(us, tid, T, R, prev)
            @unroll 8 for r in Int32(0):R-Int32(1)
                jp = r * T + tid
                φ, w4 = chain_step(w4, us, jp, T)
                dw, dz, carry = chain_noise(noise, carry, site0 + r, step, keys, sqrt_dt)
                q = 0.5f0 * noise_amplitude * (dw + SOSRA_INV_SQRT3 * dz)
                k1 = drift(φ)
                old_u = φ(0)
                chain_store!(h01, jp, old_u + dt * SOSRA_A21 * k1 + SOSRA_B21 * q, r, image)
                h02[jp] = old_u + dt * SOSRA_A31 * k1 + SOSRA_B31_B32 * q
                p[p0 + r * T] = old_u + dt * SOSRA_ALPHA1 * k1 + noise_amplitude * dw
            end
            sync_threads()
            w4 = chain_start(h01, tid, T, R, prev)
            @unroll 8 for r in Int32(0):R-Int32(1)
                jp = r * T + tid
                φ, w4 = chain_step(w4, h01, jp, T)
                k2 = drift(φ)
                us[jp] = p[p0 + r * T] + dt * SOSRA_ALPHA2 * k2
                chain_store!(h02, jp, h02[jp] + dt * SOSRA_A32 * k2, r, image)
            end
            sync_threads()
            w4 = chain_start(h02, tid, T, R, prev)
            @unroll 8 for r in Int32(0):R-Int32(1)
                jp = r * T + tid
                φ, w4 = chain_step(w4, h02, jp, T)
                k3 = drift(φ)
                chain_store!(us, jp, us[jp] + dt * SOSRA_ALPHA3 * k3, r, image)
            end
            sync_threads()
        end
        if active
            @unroll 8 for r in Int32(0):R-Int32(1)
                u[site0 + r + Int32(1)] = us[r * T + tid]
            end
        end
    end
    return nothing
end

# Longest chain a block takes. A site costs 13.5 bytes, three fields with two
# image rows on 16, which makes 16384 sites on a GH200. A longer chain keeps its
# fields in global memory.
chain_limit() = prevpow(2, 2 * shmem_limit() ÷ 27)

# Chains per block and segments per chain. Segments are 16 sites long, as in
# the 2D march at L=128. Fewer chains than a block holds make one smaller block.
function chain_layout(L, E)
    W = min(chain_limit() ÷ L, 1024, nextpow(2, E))
    S = max(1, min(L ÷ 16, 1024 ÷ W))
    return W, S
end

function chain_onchip!(u, nsteps, drift; dt, noise_amplitude, seed, step0=0)
    dt = Float32(dt)
    L, E = size(u)
    W, S = chain_layout(L, E)
    blocks = cld(E, W)
    keys = philox_keys(seed % UInt32, (seed >> 32) % UInt32)
    shmem = 12 * (L ÷ S + 2) * W * S
    args = (
        u, CuArray{Float32}(undef, blocks * W * L), Int32(E), Int32(nsteps), Int32(step0),
        keys, sqrt(dt), dt, Float32(noise_amplitude), drift, noise_structure(drift),
        Val(L), Val(W), Val(S),
    )
    kernel = @cuda launch=false maxregs=64 chain_onchip_kernel!(args...)
    CUDA.attributes(kernel.fun)[CUDA.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = shmem
    kernel(args...; threads=W * S, blocks, shmem)
    return u
end
