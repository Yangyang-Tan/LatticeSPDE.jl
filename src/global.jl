# ---- Fused SOSRA in global memory, for a lattice that does not fit on chip.
# u, h01, h02 and p stay in global memory and each stage is one pointwise
# kernel. A step reads or writes 12 fields, so its time follows the memory
# bandwidth (224 us at 2^24 sites) and does not depend on L. Drift and Philox
# counters are those of the on-chip kernel, so one seed gives one trajectory up
# to FMA contraction. At 2^24 sites a step takes 290 us for Model A, 300 us for
# KPZ and 480 us for Model B, 2 to 3 times the on-chip kernel. A configuration
# is spread over all SMs, so a single L=512 configuration of Model B takes
# 16 us per step.

@inline function pointwise_noise(::NonConserved, linear, step, keys, sqrt_dt, lattice, dims)
    w, _, z, _ = site_links((linear - Int32(1)) % UInt32, step, keys)
    return sqrt_dt * w, sqrt_dt * z
end

# The links of the neighbours behind the site are drawn again, three Philox
# calls per site in 2D, which makes stage 1 of Model B compute bound.
@inline function pointwise_noise(::Conserved, linear, step, keys, sqrt_dt, lattice, ::Val{2})
    mask, shift, _ = lattice_shifts(lattice)
    x0, y0, base, row = plane_geometry(linear, lattice)
    left = row + ((x0 - Int32(1)) & mask)
    below = base + (((y0 - Int32(1)) & mask) << shift) + x0
    wx, wy, zx, zy = site_links((linear - Int32(1)) % UInt32, step, keys)
    wx_left, _, zx_left, _ = site_links(left % UInt32, step, keys)
    _, wy_below, _, zy_below = site_links(below % UInt32, step, keys)
    dw = sqrt_dt * (wx - wx_left + wy - wy_below)
    dz = sqrt_dt * (zx - zx_left + zy - zy_below)
    return dw, dz
end

@inline function pointwise_noise(::Conserved, linear, step, keys, sqrt_dt, lattice, ::Val{1})
    mask, _, _ = lattice_shifts(lattice)
    site = linear - Int32(1)
    x0 = site & mask
    left = site - x0 + ((x0 - Int32(1)) & mask)
    wx, _, zx, _ = site_links(site % UInt32, step, keys)
    wx_left, _, zx_left, _ = site_links(left % UInt32, step, keys)
    return sqrt_dt * (wx - wx_left), sqrt_dt * (zx - zx_left)
end

@inline function pointwise_noise(::Conserved, linear, step, keys, sqrt_dt, lattice, ::Val{3})
    mask, shift, plane_shift = lattice_shifts(lattice)
    site = linear - Int32(1)
    x0 = site & mask
    y0 = (site >> shift) & mask
    z0 = (site >> plane_shift) & mask
    left = site - x0 + ((x0 - Int32(1)) & mask)
    below = site - (y0 << shift) + (((y0 - Int32(1)) & mask) << shift)
    back = site - (z0 << plane_shift) + (((z0 - Int32(1)) & mask) << plane_shift)
    wx, wy, zx, zy = site_links(site % UInt32, step, keys)
    wz, zz = site_links_z(site % UInt32, step, keys)
    wx_left, _, zx_left, _ = site_links(left % UInt32, step, keys)
    _, wy_below, _, zy_below = site_links(below % UInt32, step, keys)
    wz_back, zz_back = site_links_z(back % UInt32, step, keys)
    dw = sqrt_dt * (wx - wx_left + wy - wy_below + wz - wz_back)
    dz = sqrt_dt * (zx - zx_left + zy - zy_below + zz - zz_back)
    return dw, dz
end

function pointwise_stage1!(
    h01, h02, p, u, step, keys, sqrt_dt, dt, noise_amplitude,
    drift, noise, lattice, dims, n,
)
    id = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = blockDim().x * gridDim().x
    @inbounds for linear in id:stride:n
        φ = PeriodicSite(u, linear, lattice)
        dw, dz = pointwise_noise(noise, linear, step, keys, sqrt_dt, lattice, dims)
        q = 0.5f0 * noise_amplitude * (dw + SOSRA_INV_SQRT3 * dz)
        k1 = drift(φ)
        old_u = u[linear]
        h01[linear] = old_u + dt * SOSRA_A21 * k1 + SOSRA_B21 * q
        h02[linear] = old_u + dt * SOSRA_A31 * k1 + SOSRA_B31_B32 * q
        p[linear] = old_u + dt * SOSRA_ALPHA1 * k1 + noise_amplitude * dw
    end
    return nothing
end

function pointwise_stage2!(h02, p, h01, dt, drift, lattice, n)
    id = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = blockDim().x * gridDim().x
    @inbounds for linear in id:stride:n
        k2 = drift(PeriodicSite(h01, linear, lattice))
        p[linear] = p[linear] + dt * SOSRA_ALPHA2 * k2
        h02[linear] = h02[linear] + dt * SOSRA_A32 * k2
    end
    return nothing
end

function pointwise_stage3!(u, p, h02, dt, drift, lattice, n)
    id = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = blockDim().x * gridDim().x
    @inbounds for linear in id:stride:n
        k3 = drift(PeriodicSite(h02, linear, lattice))
        u[linear] = p[linear] + dt * SOSRA_ALPHA3 * k3
    end
    return nothing
end

function lattice_global!(u, nsteps, drift; dt, noise_amplitude, seed, step0=0)
    dt = Float32(dt)
    noise_amplitude = Float32(noise_amplitude)
    lattice = Val(size(u, 1))
    n = Int32(length(u))
    keys = philox_keys(seed % UInt32, (seed >> 32) % UInt32)
    noise = noise_structure(drift)
    h01 = similar(u)
    h02 = similar(u)
    p = similar(u)
    threads = 1024
    blocks = min(cld(length(u), threads), grid_blocks())
    for s in 0:nsteps-1
        step = (step0 + s) % UInt32
        @cuda threads=threads blocks=blocks pointwise_stage1!(
            h01, h02, p, u, step, keys, sqrt(dt), dt, noise_amplitude,
            drift, noise, lattice, Val(ndims(u) - 1), n,
        )
        @cuda threads=threads blocks=blocks pointwise_stage2!(h02, p, h01, dt, drift, lattice, n)
        @cuda threads=threads blocks=blocks pointwise_stage3!(u, p, h02, dt, drift, lattice, n)
    end
    return u
end
