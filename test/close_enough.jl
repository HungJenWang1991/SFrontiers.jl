# Shared by the tests: do two computed results agree?
#
# Two computations of the same number can differ in their last digits: the Julia version, the processor and the order
# of the operations all matter. So `_agree(a, b)` asks for agreement to about 8 significant digits (4 when either side
# is Float32), not for equal bits. A difference below 1e-12 (1e-6 for Float32) also counts as agreement, for numbers that
# are zero up to rounding. An array is judged as a whole, by its norm, and NaN agrees with NaN. Tuples, named tuples,
# dictionaries and data frames are compared entry by entry. Names, counts, flags and text must be equal.
#
# Use `≈`, which has no absolute part, for very small numbers (p-values, tail probabilities, lower bounds).
# Use `==` for values that are passed through or set (starting values the user gives, bounds, names, draw sequences).

using ForwardDiff: ForwardDiff
using DataFrames: AbstractDataFrame

_has_f32(a) = ForwardDiff.valtype(eltype(a)) === Float32

function _close(a, b, rtol)
    r, t = _has_f32(a) || _has_f32(b) ? (1e-4, 1e-6) : (1e-8, 1e-12)
    return isapprox(a, b; rtol = rtol === nothing ? r : rtol, atol = t, nans = true)
end

_agree(a, b; rtol = nothing) = isequal(a, b)          # names, text, symbols, nothing, missing

_agree(a::Integer, b::Integer; rtol = nothing) = a == b

_agree(a::Real, b::Real; rtol = nothing) = _close(a, b, rtol)

_agree(a::ForwardDiff.Dual, b::ForwardDiff.Dual; rtol = nothing) = _agree([a], [b]; rtol = rtol)

function _agree(a::AbstractArray, b::AbstractArray; rtol = nothing)
    size(a) == size(b) || return false
    if eltype(a) <: ForwardDiff.Dual && eltype(b) <: ForwardDiff.Dual
        np = ForwardDiff.npartials(eltype(a))
        np == ForwardDiff.npartials(eltype(b)) || return false
        return _agree(ForwardDiff.value.(a), ForwardDiff.value.(b); rtol = rtol) &&
               all(k -> _agree(ForwardDiff.partials.(a, k), ForwardDiff.partials.(b, k); rtol = rtol), 1:np)
    elseif eltype(a) <: AbstractFloat && eltype(b) <: AbstractFloat
        return _close(a, b, rtol)
    end
    return all(_agree(x, y; rtol = rtol) for (x, y) in zip(a, b))
end

_agree(a::Tuple, b::Tuple; rtol = nothing) =
    length(a) == length(b) && all(_agree(x, y; rtol = rtol) for (x, y) in zip(a, b))

_agree(a::NamedTuple, b::NamedTuple; rtol = nothing) =
    keys(a) == keys(b) && all(_agree(a[k], b[k]; rtol = rtol) for k in keys(a))

_agree(a::AbstractDict, b::AbstractDict; rtol = nothing) =
    keys(a) == keys(b) && all(_agree(a[k], b[k]; rtol = rtol) for k in keys(a))

_agree(a::AbstractDataFrame, b::AbstractDataFrame; rtol = nothing) =
    names(a) == names(b) && _agree(Matrix(a), Matrix(b); rtol = rtol)
