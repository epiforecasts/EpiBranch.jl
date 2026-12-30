module EpiBranchMooncakeExt

using EpiBranch: EpiBranch
using Mooncake: Mooncake, CoDual, Dual, MutableTangent, NoRData, Tangent, primal, tangent

# Zero adjoints for functions that Mooncake cannot differentiate and that
# return results independent of the parameters.
Mooncake.@zero_adjoint Mooncake.DefaultCtx Tuple{typeof(EpiBranch._resolved_key), Symbol}
Mooncake.@zero_adjoint Mooncake.DefaultCtx Tuple{typeof(EpiBranch._has_exact_chain_size), Any}

# The closed-form checks read task-local storage, which crashes Julia in forward
# mode, so they need a rule in both modes.
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(EpiBranch._reporting_closed_form_readable), Any, Any}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(EpiBranch.has_single_type_law), Any}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(EpiBranch._has_closed_form_law), Any}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(EpiBranch._probing_closed_form)}
# Forward mode only: in reverse mode a rule here would let the count-level
# simulator run and return a gradient that ignores the parameters.
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(EpiBranch._campaigns_readable), Any} ForwardMode

for f in EpiBranch._MODEL_CHECKS
    @eval Mooncake.@zero_adjoint Mooncake.DefaultCtx Tuple{typeof($f), Vararg{Any}}
end

const _SimulateNCall = Tuple{
    typeof(Core.kwcall), NamedTuple, typeof(EpiBranch._simulate_n), Any, Type,
    EpiBranch.TransmissionModel, Int, EpiBranch.SimOpts,
}

Mooncake.@is_primitive Mooncake.DefaultCtx Mooncake.ReverseMode _SimulateNCall

function Mooncake.rrule!!(::CoDual{typeof(Core.kwcall)}, args::Vararg{CoDual, 7})
    throw(
        ArgumentError(
            "Mooncake cannot differentiate a simulation. A `loglikelihood` that has to " *
                "simulate (a model with interventions, say) is a noisy estimate with no " *
                "useful gradient: fit it with a sampler that needs only likelihood values, " *
                "such as `MH()`."
        )
    )
end


# Forward mode crashes Julia on task-local storage, which a run that follows
# each person reads for its buffers. Refuse it instead.
const _POOLED_MESSAGE = "Mooncake forward mode cannot differentiate a simulation that follows " *
    "each person. Use reverse mode with a closed-form likelihood, or a " *
    "sampler that needs only likelihood values."

_refuse_person_level() = throw(ArgumentError(_POOLED_MESSAGE))

Mooncake.@is_primitive Mooncake.DefaultCtx Mooncake.ForwardMode Tuple{typeof(EpiBranch._take_pooled!), Any}
Mooncake.@is_primitive Mooncake.DefaultCtx Mooncake.ForwardMode Tuple{typeof(EpiBranch._return_pooled!), Any}
Mooncake.frule!!(::Dual{typeof(EpiBranch._take_pooled!)}, ::Dual) = _refuse_person_level()
Mooncake.frule!!(::Dual{typeof(EpiBranch._return_pooled!)}, ::Dual) = _refuse_person_level()

# A count-level run draws its counts as integers, which drop the derivative.
# Forward mode refuses a run whose state depends on a parameter. Reverse mode
# cannot tell on the way forward whether it does, so the run sets the adjoint
# of what it was built from to NaN: a gradient that depends on the run is NaN
# rather than a silent zero, and one that does not is unchanged.
const _COUNT_MESSAGE = "Mooncake cannot differentiate a count-level simulation whose model " *
    "depends on a parameter: the counts are integers, so the gradient would be zero. " *
    "Use a closed-form likelihood, or a sampler that needs only likelihood values."

_nonzero(x::AbstractFloat) = !iszero(x)
_nonzero(t::Union{Tangent, MutableTangent}) = _nonzero(t.fields)
_nonzero(t::Union{Tuple, NamedTuple}) = any(_nonzero, t)
_nonzero(t::AbstractArray) = any(_nonzero, t)
_nonzero(t) = false

_poison(x::AbstractFloat) = oftype(x, NaN)
_poison(t::Tangent) = Tangent(map(_poison, t.fields))
_poison(t::Union{Tuple, NamedTuple}) = map(_poison, t)
# Mutable tangents and arrays are shared with the caller. Poison them in place.
function _poison(t::MutableTangent)
    t.fields = map(_poison, t.fields)
    return t
end
function _poison(t::AbstractArray)
    map!(_poison, t, t)
    return t
end
_poison(t) = t

Mooncake.@is_primitive Mooncake.DefaultCtx Mooncake.ForwardMode Tuple{typeof(EpiBranch._count_advance!), Any, Any}
function Mooncake.frule!!(::Dual{typeof(EpiBranch._count_advance!)}, s::Dual, max_time::Dual)
    _nonzero(tangent(s)) && throw(ArgumentError(_COUNT_MESSAGE))
    return Dual(EpiBranch._count_advance!(primal(s), primal(max_time)), tangent(s))
end

Mooncake.@is_primitive Mooncake.DefaultCtx Mooncake.ReverseMode Tuple{typeof(EpiBranch._count_advance!), Any, Any}
struct _CountPullback{T}
    t::T
end
function (p::_CountPullback)(::NoRData)
    p.t.fields = merge(p.t.fields, map(_poison, NamedTuple{(:model, :layers, :rule)}(p.t.fields)))
    return NoRData(), NoRData(), NoRData()
end
function Mooncake.rrule!!(::CoDual{typeof(EpiBranch._count_advance!)}, s::CoDual, max_time::CoDual)
    EpiBranch._count_advance!(primal(s), primal(max_time))
    return s, _CountPullback(tangent(s))
end

end
