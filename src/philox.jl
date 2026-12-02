# Each link normal is a pure function of (seed, step, site), so a kernel can
# regenerate a neighbour's link instead of reading a stored 4N-float array.

const PHILOX_M0 = 0xD2511F53
const PHILOX_M1 = 0xCD9E8D57
const PHILOX_W0 = 0x9E3779B9
const PHILOX_W1 = 0xBB67AE85
# The 2^-33 shift keeps u away from 0, as in cuRAND. The angle lies in [-π, π),
# where __sinf and __cosf have absolute error below 2^-21.4.
const BM_U_SCALE = Float32(2.0^-32)
const BM_U_SHIFT = Float32(2.0^-33)
const BM_V_SCALE = Float32(π * 2.0^-31)
const BM_V_SHIFT = Float32(π * 2.0^-32)

# Round keys of Philox4x32-10, (k0, k1) bumped by the Weyl constants each round.
# A kernel that receives them as arguments skips the two key additions per round
# in every call (about 22 instructions per site and step on chip).
@inline function philox_keys(k0, k1)
    return ntuple(Val(20)) do i
        r = UInt32((i - 1) >> 1)
        if isodd(i)
            k0 + r * PHILOX_W0
        else
            k1 + r * PHILOX_W1
        end
    end
end

# Philox4x32-10 (Salmon et al., SC'11), the generator behind cuRAND's PHILOX4_32_10.
@inline function philox(c0, c1, c2, c3, keys::NTuple{20, UInt32})
    Base.Cartesian.@nexprs 10 r -> begin
        p0 = UInt64(PHILOX_M0) * c0
        p1 = UInt64(PHILOX_M1) * c2
        hi0 = (p0 >> 32) % UInt32
        hi1 = (p1 >> 32) % UInt32
        c0, c1, c2, c3 = hi1 ⊻ c1 ⊻ keys[2r-1], p1 % UInt32, hi0 ⊻ c3 ⊻ keys[2r], p0 % UInt32
    end
    return c0, c1, c2, c3
end

@inline philox(c0, c1, c2, c3, k0, k1) = philox(c0, c1, c2, c3, philox_keys(k0, k1))

@inline function box_muller(a, b)
    u = a * BM_U_SCALE + BM_U_SHIFT
    v = (b % Int32) * BM_V_SCALE + BM_V_SHIFT
    s = @fastmath sqrt(-2.0f0 * log(u))
    return @fastmath(s * sin(v)), @fastmath(s * cos(v))
end

# (wx, zx) use the first Box-Muller pair and (wy, zy) the second, so a
# neighbour that needs one direction only pays for one pair.
@inline function site_links(site, step, keys::NTuple{20, UInt32})
    r0, r1, r2, r3 = philox(site, step, 0x00000000, 0x00000000, keys)
    wx, zx = box_muller(r0, r1)
    wy, zy = box_muller(r2, r3)
    return wx, wy, zx, zy
end

# One Philox call gives the x and y links of a site. The z links of a 3D site
# take a second call, with the third counter word set to 1.
@inline function site_links_z(site, step, keys)
    r0, r1, _, _ = philox(site, step, 0x00000001, 0x00000000, keys)
    return box_muller(r0, r1)
end
