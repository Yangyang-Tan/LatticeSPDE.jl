# ---- Noise. Fluctuation-dissipation ties the noise to the mobility operator of
# the drift, so its structure is a property of the dynamics. Conserved noise is
# the lattice divergence of link noise and keeps M fixed to roundoff.

struct Conserved end
struct NonConserved end
noise_structure(::ModelA) = NonConserved()
noise_structure(::ModelB) = Conserved()
noise_structure(::KPZ) = NonConserved()
noise_structure(d::SiteDrift) = d.noise

# Noise of the column march, which walks up a column one site per row. The
# carry is what the next row needs. For conserved noise these are the y links
# of the site, so only the first row of a column draws the links below again.
@inline march_carry(::NonConserved, below, step, keys) = nothing

@inline function march_carry(::Conserved, below, step, keys)
    _, wy, _, zy = site_links(below % UInt32, step, keys)
    return wy, zy
end

@inline function march_noise(::NonConserved, carry, site, step, keys, sqrt_dt, left)
    w, _, z, _ = site_links(site % UInt32, step, keys)
    return sqrt_dt * w, sqrt_dt * z, carry
end

@inline function march_noise(::Conserved, carry, site, step, keys, sqrt_dt, left)
    wx, wy, zx, zy = site_links(site % UInt32, step, keys)
    wx_left, zx_left = left_links(wx, zx, left...)
    wy_below, zy_below = carry
    dw = sqrt_dt * (wx - wx_left + wy - wy_below)
    dz = sqrt_dt * (zx - zx_left + zy - zy_below)
    return dw, dz, (wy, zy)
end

# The x links of the left neighbour come from the next lane down. At L=32 a
# warp covers a whole row and lane 0 takes lane 31. Otherwise lane 0 reads the
# boundary links drawn before the stage.
@inline function left_links(wx, zx, lane, k, bwx, bzx, ::Val{L}) where L
    if L == 32
        src = ((lane - Int32(1)) & Int32(31)) + Int32(1)
        return shfl_sync(FULL_MASK, wx, src), shfl_sync(FULL_MASK, zx, src)
    end
    wx_left = shfl_up_sync(FULL_MASK, wx, Int32(1))
    zx_left = shfl_up_sync(FULL_MASK, zx, Int32(1))
    if lane == Int32(0)
        wx_left = @inbounds bwx[k]
        zx_left = @inbounds bzx[k]
    end
    return wx_left, zx_left
end

# x links of the sites x = 32w - 1 of every row, the left neighbours of lane 0
# of warp w. They cost one Philox call per 32 sites. row0 is the 0-based global
# index of the first site of the block.
@inline boundary_links!(::NonConserved, bwx, bzx, row0, step, keys, tid, rows, lattice) = nothing

@inline function boundary_links!(::Conserved, bwx, bzx, row0, step, keys, tid, rows, ::Val{L}) where L
    W = Int32(L ÷ 32)
    if L > 32 && tid <= rows * W
        k = tid - Int32(1)
        y = k ÷ W
        x = ((k - y * W) * Int32(32) - Int32(1)) & Int32(L - 1)
        wx, _, zx, _ = site_links((row0 + y * Int32(L) + x) % UInt32, step, keys)
        @inbounds bwx[tid] = wx
        @inbounds bzx[tid] = zx
    end
    return nothing
end

# Boundary links of a block of `rows` rows, none at L=32.
function boundary_count(L, rows)
    if L > 32
        return rows * (L ÷ 32)
    end
    return 0
end

# Image offset of a site in row r of a column march, for strips of R rows.
@inline function row_image(r, R, yo_first, yo_last)
    if r < Int32(2)
        return yo_first
    elseif r >= R - Int32(2)
        return yo_last
    end
    return Int32(0)
end
