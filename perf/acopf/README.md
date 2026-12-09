# Vectorized AC-OPF on ArrayDiff (first-order, GPU-ready)

Two AC-OPF formulations written as *whole-vector* expressions
(matrix–vector products + broadcasts) so ArrayDiff's array tape evaluates
them with a handful of `mul!`/broadcast kernels — the same code path on CPU
(`Vector{Float64}`), JLArrays (GPU semantics without a GPU) and CUDA
(`CuVector{Float64}`):

1. **rect** — the JuMP tutorial (`optimal_power_flow.jl`) form: rectangular
   complex voltages, power balance `S_G - S_D = V .* conj(Y V)` split into
   real/imaginary parts with the sparse bus admittance components `G`, `B`.
2. **polar** — the GenOpt/ExaModels (`examples/opf.jl`) form: polar voltages,
   branch flows with `sin`/`cos` of angle differences, incidence
   gather/scatter for the nodal balance.

The augmented-Lagrangian solver compiles each group of equality constraints
to an ArrayDiff residual evaluator. It introduces bounded slack variables for
inequalities and projects the inner iterations onto the variable bounds.

## Structured constants

ArrayDiff retains each constant matrix in its original shape and calls its
`LinearAlgebra.mul!` method. The example uses two matrix types with
broadcast-based products.

* `GatherMatrix` has one unit entry per row. Its forward product gathers bus
  values at the branches or generators. Its transpose accumulates their
  contributions at each bus using padded indices.
* `ELLMatrix` stores the admittance matrices and their transposes as padded
  sparse rows. The example also accepts `SparseMatrixCSC` and dense matrices.

## Files

| file | purpose |
|---|---|
| `../structured_matrices.jl` | `GatherMatrix`, `ELLMatrix`, `map_storage` (device transfer) |
| `data.jl` | `case9mod()` (tutorial data, per-unit) and `parse_polar_case` (PowerModels) |
| `models.jl` | `build_rect`, `build_polar` → `ALProblem` |
| `../augmented_lagrangian.jl` | first-order AL (projected Adam), storage-generic |
| `reference.jl` | Ipopt references (scalar JuMP model / PowerModels) |
| `main.jl` | CPU end-to-end: solve both forms, compare with Ipopt |
| `check_derivatives.jl` | finite-difference checks of all residual groups |
| `gpu_check.jl` | run everything on `JLArray` with scalar indexing disallowed |
| `run_gpu.jl` | CUDA driver (needs a GPU machine; `Pkg.add("CUDA")` first) |

## Running

```sh
cd perf/acopf
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. check_derivatives.jl   # derivative correctness
julia --project=. main.jl                # CPU solves vs Ipopt
julia --project=. gpu_check.jl           # GPU-semantics via JLArrays
julia --project=. run_gpu.jl case9.m     # on a machine with an NVIDIA GPU
```

The development container had no GPU: `run_gpu.jl` is untested on real
hardware, but `gpu_check.jl` runs the identical code paths under GPUArrays'
scalar-indexing ban, which catches the class of bugs that breaks CUDA runs
(it already caught one: `cumsum!` on vectors silently falls back to a scalar
loop on GPU arrays).

## CPU results from the original AC-OPF branch

Objectives vs Ipopt with the default Adam + SPG-polish schedule:

| problem | Ipopt | first-order AL | gap | max violation |
|---|---|---|---|---|
| rect case9mod | 3087.84 | 3088.09 | 0.008% | 3.5e-7 |
| polar case9 | 347.70 | 348.39 | 0.20% | 1.5e-7 |
| polar case14 | 8081.52 | 8092.90 | 0.14% | 1.8e-7 |
| polar case30 | 204.97 | 205.89 | 0.45% | 7.5e-7 |

`bench_cpu.jl` (AL gradient = 8 residual forward+J'v passes + objective
gradient, polar form):

| case | GatherMatrix | SparseMatrixCSC |
|---|---|---|
| case9 (9 buses) | 64 µs | 52 µs |
| case118 (118 buses) | 281 µs | 110 µs |
| case1354 (1354 buses) | 2.75 ms | 1.54 ms |

On CPU, `SparseMatrixCSC`'s tight loops win — use `use_gather = false`
there. The structured types exist for the GPU, where kernel count, coalesced
access and the absence of row-pointer indirection/atomics matter;
`run_gpu.jl` times GatherMatrix against CUSPARSE CSR to check that claim on
real hardware.
