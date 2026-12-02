module LatticeSPDE

using CUDA, DiffEqNoiseProcess, Random, StochasticDiffEq

const SciMLBase = StochasticDiffEq.SciMLBase

export LatticeSOSRA, lattice_problem, lattice_sosra!
export LatticeDrift, SiteDrift, ModelA, ModelB, KPZ, Conserved, NonConserved

include("philox.jl")
include("sosra.jl")
include("drift.jl")
include("layouts.jl")
include("noise.jl")
include("onchip2d.jl")
include("onchip1d.jl")
include("onchip3d.jl")
include("global.jl")
include("fields.jl")
include("sciml.jl")

end
