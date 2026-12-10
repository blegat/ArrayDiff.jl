function Base.show(io::IO, ::MIME"text/plain", v::GenericArrayExpr)
    return print(io, Base.summary(v))
end

function Base.show(io::IO, v::GenericArrayExpr)
    return show(io, MIME"text/plain"(), v)
end
