# Finite binary64 enclosures for the polynomial arithmetic in path_tube.jl.
# Each rounded primitive is widened by one representable neighbor. No
# fast-math, fused dot products, or machine-wide rounding-mode changes.
struct TubePrecisionLoss <: Exception end

struct TubeBound <: Real
    lo::Float64
    hi::Float64
    function TubeBound(lo::Float64,hi::Float64)
        isfinite(lo) && isfinite(hi) && lo <= hi || throw(TubePrecisionLoss())
        new(lo,hi)
    end
end
TubeBound(x::Float64) = TubeBound(x,x)
TubeBound(x::TubeBound) = x
function TubeBound(x::Rational)
    y = Float64(x)
    isfinite(y) || throw(TubePrecisionLoss())
    exact_y = Rational{BigInt}(y)
    exact_y == x && return TubeBound(y)
    lo,hi = exact_y < x ? (y,nextfloat(y)) : (prevfloat(y),y)
    bound = TubeBound(lo,hi)
    Rational{BigInt}(lo) <= x <= Rational{BigInt}(hi) || throw(TubePrecisionLoss())
    return bound
end
TubeBound(x::Union{Bool,Int}) = -2^53 <= x <= 2^53 ? TubeBound(Float64(x)) :
    TubeBound(prevfloat(Float64(x)),nextfloat(Float64(x)))
# The fast verifier is called only on binary64 input vectors and model data.
Base.convert(::Type{TubeBound},x::Real) = TubeBound(x)
Base.promote_rule(::Type{TubeBound},::Type{T}) where {T<:Union{Int,Bool,Float64}} = TubeBound
Base.zero(::Type{TubeBound}) = TubeBound(0.)
Base.one(::Type{TubeBound}) = TubeBound(1.)
Base.iszero(x::TubeBound) = iszero(x.lo) && iszero(x.hi)
Base.isone(x::TubeBound) = isone(x.lo) && isone(x.hi)
Base.:(==)(a::TubeBound,b::TubeBound) = a.lo == b.lo && a.hi == b.hi
Base.:-(x::TubeBound) = TubeBound(-x.hi,-x.lo)
Base.abs(x::TubeBound) = x.lo >= 0 ? x : x.hi <= 0 ? -x : TubeBound(0.,max(-x.lo,x.hi))
Base.min(a::TubeBound,b::TubeBound) = TubeBound(min(a.lo,b.lo),min(a.hi,b.hi))
Base.max(a::TubeBound,b::TubeBound) = TubeBound(max(a.lo,b.lo),max(a.hi,b.hi))

function Base.:+(a::TubeBound,b::TubeBound)
    iszero(a) && return b
    iszero(b) && return a
    return TubeBound(prevfloat(a.lo+b.lo),nextfloat(a.hi+b.hi))
end
Base.:-(a::TubeBound,b::TubeBound) = a+(-b)

function Base.:*(a::TubeBound,b::TubeBound)
    (iszero(a) || iszero(b)) && return zero(TubeBound)
    isone(a) && return b
    isone(b) && return a
    products = (a.lo*b.lo,a.lo*b.hi,a.hi*b.lo,a.hi*b.hi)
    return TubeBound(prevfloat(minimum(products)),nextfloat(maximum(products)))
end
function Base.:/(a::TubeBound,b::TubeBound)
    b.lo <= 0 <= b.hi && throw(TubePrecisionLoss())
    return a*TubeBound(prevfloat(1/b.hi),nextfloat(1/b.lo))
end

tube_lower(x) = x
tube_lower(x::TubeBound) = x.lo
tube_upper(x) = x
tube_upper(x::TubeBound) = x.hi
tube_guess(x) = Float64(x)
tube_guess(x::TubeBound) = x.lo/2+x.hi/2
