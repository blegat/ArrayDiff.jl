"""
    ArrayNonlinearFunction{N} <: MOI.AbstractVectorFunction

Represents an N-dimensional array-valued nonlinear function for MOI.

The `output_dimension` is `prod(size)`, the length of the vectorization of the
array, since `MOI.AbstractVectorFunction` cannot represent multidimensional
arrays. No actual vectorization node is added to the expression graph.

## Fields

  - `head::Symbol`: the operator (e.g., `:*`, `:tanh`)
  - `args::Vector{Any}`: arguments, which may be `ArrayNonlinearFunction`,
    `MOI.ScalarNonlinearFunction`, `MOI.VariableIndex`, `Float64`,
    `Vector{Float64}`, `Matrix{Float64}`, or
    `GenOpt.ContiguousArrayOfVariables`
  - `size::NTuple{N,Int}`: the dimensions of the output array
  - `broadcasted::Bool`: whether this is a broadcasted operation
"""
struct ArrayNonlinearFunction{N} <: MOI.AbstractVectorFunction
    head::Symbol
    args::Vector{Any}
    size::NTuple{N,Int}
    broadcasted::Bool
end

function MOI.output_dimension(f::ArrayNonlinearFunction)
    return prod(f.size)
end

function Base.copy(f::ArrayNonlinearFunction{N}) where {N}
    return ArrayNonlinearFunction{N}(
        f.head,
        copy(f.args),
        f.size,
        f.broadcasted,
    )
end

# map_indices: remap MOI.VariableIndex values during MOI.copy_to
function MOI.Utilities.map_indices(
    index_map::F,
    f::ArrayNonlinearFunction{N},
) where {F<:Function,N}
    new_args = Any[_map_indices_arg(index_map, a) for a in f.args]
    return ArrayNonlinearFunction{N}(f.head, new_args, f.size, f.broadcasted)
end

function _map_indices_arg(index_map::F, x::ArrayNonlinearFunction) where {F}
    return MOI.Utilities.map_indices(index_map, x)
end

function _map_indices_arg(::F, x::AbstractArray{<:Real}) where {F}
    return x
end

function _map_indices_arg(::F, x::Real) where {F}
    return x
end

function _map_indices_arg(index_map::F, x) where {F}
    return MOI.Utilities.map_indices(index_map, x)
end
