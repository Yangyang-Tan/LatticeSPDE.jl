# LatticeSPDE.jl

LatticeSPDE.jl integrates stochastic partial differential equations with additive noise on periodic lattices, on NVIDIA GPUs through [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl). It advances a whole ensemble of configurations at once with the fixed-step stochastic Runge–Kutta method SOSRA.

The whole time step runs inside one GPU kernel. Drift, noise and the three Runge–Kutta stages are fused, and the random numbers come from a counter-based Philox generator inside the kernel. A configuration that fits the shared memory of a GPU processor stays there for all time steps of a launch, so global memory is read once and written once. Lattices that do not fit keep their fields in global memory and use one fused kernel per stage.

The solver plugs into the SciML interface as the algorithm `LatticeSOSRA()`.

## Installation

```julia
using Pkg
Pkg.add("LatticeSPDE")
```

The package needs Julia 1.12, CUDA.jl 6 and an NVIDIA GPU. It was developed and tested on an NVIDIA GH200, which is an H100-class GPU. Other GPUs are untested. The limits of the device, such as its shared memory per block, are read at run time.

## Quick start

Model B dynamics of the two-dimensional φ⁴ theory for an ensemble of 1024 configurations.

```julia
using LatticeSPDE, CUDA, StochasticDiffEq

u0 = 0.1f0 * randn(Float32, 128, 128, 1024)
drift = ModelB(; κ=0.34f0, λ=1.0f0)
prob = lattice_problem(drift, u0, (0.0f0, 10.0f0), sqrt(2.0f0))
sol = solve(prob, LatticeSOSRA(); dt=0.005f0, saveat=1.0f0, seed=1)
```

`sol.u` holds the saved ensembles as `CuArray`s. `lattice_sosra!(u, nsteps, drift; dt, noise_amplitude, seed)` advances a `CuArray` in place without building a solution object.

## Your own equation

The equations have the form

```
∂φ/∂t = f(φ and its neighbours) + a ξ
```

where `a` is a constant amplitude and `ξ` is Gaussian noise. You write `f` for one lattice site. `φ(dx, dy)` is the field at the site shifted by `(dx, dy)`, up to two sites away. The package takes care of the periodic boundary, the noise and the time stepping.

```julia
# KPZ equation, ∂h/∂t = ν ∇²h + (λ/2) (∇h)² + noise
function kpz(h, p)
    ν, half_λ = p
    c = h(0, 0)
    right, left = h(1, 0) - c, c - h(-1, 0)
    up, down = h(0, 1) - c, c - h(0, -1)
    gradient2 = (right^2 + right * left + left^2 + up^2 + up * down + down^2) / 3
    return ν * (right - left + up - down) + half_λ * gradient2
end

drift = SiteDrift(kpz, (1.0f0, 2.0f0), NonConserved())
```

The function runs inside the GPU kernel as it is written, so it may use any code a CUDA.jl kernel can run, for example `sin`, `exp` or a branch on the field value. Use `Float32` parameters and constants. A `Float64` constant makes the kernel compute in double precision and slows it down.

The third argument is the noise.

| Noise | Meaning |
|---|---|
| `NonConserved()` | Independent white noise at every site. |
| `Conserved()` | Lattice divergence of white noise on the links. The sum of the field over the lattice stays fixed. |

## Dimensions and coupled fields

The shape of the array fixes the dimension. The number of shifts that `φ` takes follows it.

| Dimension | Array | Neighbour |
|---|---|---|
| 1 | `(L, E)` | `φ(dx)` |
| 2 | `(L, L, E)` | `φ(dx, dy)` |
| 3 | `(L, L, L, E)` | `φ(dx, dy, dz)` |

`L` is a power of two and `E` is the number of configurations.

For several coupled fields, pass one noise per field as a tuple and return one value per field. The field index is the first argument of `φ`, and the array has one more index before the ensemble, for example `(L, L, n, E)` in two dimensions.

```julia
# Model C. A non-conserved order parameter φ1 coupled to a conserved density φ2.
function model_c(φ, p)
    r, u, g = p
    a, b = φ(1, 0, 0), φ(2, 0, 0)
    na = (φ(1, -1, 0), φ(1, 1, 0), φ(1, 0, -1), φ(1, 0, 1))
    nb = (φ(2, -1, 0), φ(2, 1, 0), φ(2, 0, -1), φ(2, 0, 1))
    f1 = sum(na) - 4a - r * a - u * a^3 - 2g * b * a
    f2 = sum(nb) - 4b + g * (sum(x -> x^2, na) - 4a^2)
    return f1, f2
end

drift = SiteDrift(model_c, (-0.5f0, 1.0f0, 0.3f0), (NonConserved(), Conserved()))
u0 = 0.1f0 * randn(Float32, 64, 64, 2, 256)
```

## Which lattices stay on the GPU processor

The choice is automatic. The table holds for a GH200 with 227 KiB of shared memory per block.

| Case | In shared memory | In global memory |
|---|---|---|
| One field, 1D | chains up to 16384 sites | longer chains |
| One field, 2D | L from 32 to 256 | L below 32 and from 512 |
| One field, 3D | L = 16 and 32 | other sizes |
| n coupled fields, 1D | n L up to about 15000 | longer chains |
| n coupled fields, 2D | L up to 64 for n up to 3 | larger lattices |
| n coupled fields, 3D | L = 16 for n up to 3 | larger lattices |

On the GH200 the shared-memory kernels are about 20 times faster than the generic `SOSRA()` of StochasticDiffEq.jl on the same problem, and 2 to 3 times faster than the global-memory kernels of this package. For a few large configurations the global-memory kernels are the better choice, because they spread one configuration over the whole GPU.

## Reproducibility

Every random number is a function of the seed, the time step and the index of the value in the array. A run split into several launches, for example by `saveat`, gives the same bits as one launch. The shared-memory and the global-memory kernels agree to rounding.

## Limits of version 0.1

- Additive noise, fixed time step, periodic boundary, `Float32`, `L` a power of two.
- The drift does not depend on time explicitly and reaches at most two sites.
- All fields share one noise amplitude.
- Conserved noise with generic SciML algorithms exists in 2D for one field. `LatticeSOSRA()` has it in every case.

## Tests

The tests need a CUDA GPU. Without one only the generator is tested.

```julia
using Pkg
Pkg.test("LatticeSPDE")
```

They compare the kernels with a SOSRA integration on the CPU that uses the same random numbers, the shared-memory kernels with the global-memory ones, and the equilibrium fluctuations of the free field with the exact lattice result in one, two and three dimensions.
