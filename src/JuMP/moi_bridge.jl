# Conversion from JuMP array types to MOI ArrayNonlinearFunction.

# ── moi_function: JuMP → MOI ─────────────────────────────────────────────────

function JuMP.moi_function(x::ArrayOfVariables{T,N}) where {T,N}
    return ArrayOfContiguousVariables{N}(x.offset, x.size)
end

function JuMP.moi_function(x::GenericArrayExpr{V,N}) where {V,N}
    args = Any[JuMP.moi_function(a) for a in x.args]
    return ArrayNonlinearFunction{N}(x.head, args, x.size, x.broadcasted)
end

# Preserve the vector expression as a single node. JuMP's AbstractVector
# method would index it element by element.
# https://github.com/jump-dev/JuMP.jl/blob/35669eb339a93a7a5b8b7687bc635c2b6ef35252/src/jump_moi_function.jl#L460-L465
function JuMP.moi_function(
    model::JuMP.GenericModel,
    x::GenericArrayExpr{V,1},
) where {V}
    JuMP.check_belongs_to_model(x, model)
    return JuMP.moi_function(x)
end

JuMP.moi_function(x::AbstractArray{<:Real}) = x

function JuMP.check_belongs_to_model(
    x::GenericArrayExpr,
    model::JuMP.AbstractModel,
)
    for arg in x.args
        if !(arg isa AbstractArray{<:Real})
            JuMP.check_belongs_to_model(arg, model)
        end
    end
    return
end

function JuMP.check_belongs_to_model(
    x::ArrayOfVariables,
    model::JuMP.AbstractModel,
)
    if x.model !== model && !isempty(x)
        JuMP.check_belongs_to_model(x[1], model)
    end
    return
end

# ── Vector constraints over array expressions ────────────────────────────────
#
# `@constraint(model, expr in set)` where `expr` is an `AbstractJuMPArray`
# (e.g. a vectorized residual `Pg .- Pd .- ...`) and `set` is a vector set
# (`MOI.Zeros`, `MOI.Nonnegatives`, `MOI.Nonpositives`). JuMP's default
# `VectorConstraint` scalarizes the function (`func[idx]` for each index),
# which our array expressions deliberately don't support. Instead we keep the
# expression whole: `moi_function` turns it into a single
# `ArrayNonlinearFunction`, preserving the vectorized structure end-to-end.
#
# Relies on JuMP #3451 (`moi_function`/`_is_real` over `AbstractArray`).

struct _ArrayVectorConstraint{F<:AbstractJuMPArray,S<:MOI.AbstractVectorSet} <:
       JuMP.AbstractConstraint
    func::F
    set::S
end

function JuMP.build_constraint(
    _error::Function,
    func::AbstractJuMPArray,
    set::MOI.AbstractVectorSet,
)
    n = length(func)
    if n != MOI.dimension(set)
        _error(
            "Dimension of the function ($n) does not match the dimension of " *
            "the set ($(MOI.dimension(set))).",
        )
    end
    return _ArrayVectorConstraint(func, set)
end

# JuMP's generic constraint methods use the stored function and set.
JuMP.shape(::_ArrayVectorConstraint) = JuMP.VectorShape()
