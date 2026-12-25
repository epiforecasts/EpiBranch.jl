module EpiBranchMooncakeExt

using EpiBranch: EpiBranch
using Mooncake: Mooncake, CoDual, Dual

# Zero derivatives, in forward and reverse mode, for functions that Mooncake cannot
# differentiate and that return results independent of the parameters.
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(EpiBranch._resolved_key), Symbol}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(EpiBranch._reporting_closed_form_readable), Any, Any}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(EpiBranch.has_single_type_law), Any}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(EpiBranch._has_closed_form_law), Any}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(EpiBranch._has_exact_chain_size), Any}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(EpiBranch._probing_closed_form)}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(EpiBranch._campaigns_readable), Any}

for f in EpiBranch._MODEL_CHECKS
    @eval Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof($f), Vararg{Any}}
end

const _SimulateNCall = Tuple{
    typeof(Core.kwcall), NamedTuple, typeof(EpiBranch._simulate_n), Any, Type,
    EpiBranch.TransmissionModel, Int, EpiBranch.SimOpts,
}

Mooncake.@is_primitive Mooncake.DefaultCtx Mooncake.ForwardMode _SimulateNCall
Mooncake.@is_primitive Mooncake.DefaultCtx Mooncake.ReverseMode _SimulateNCall

# Every individual-level run takes its workspace here, from task-local storage, where
# forward mode would crash Julia.
Mooncake.@is_primitive Mooncake.DefaultCtx Mooncake.ForwardMode Tuple{typeof(EpiBranch._take_pooled!), Type}

# Every count-level run advances here. Its integer draws would drop the derivative
# without an error.
Mooncake.@is_primitive Mooncake.DefaultCtx Tuple{typeof(EpiBranch._count_advance!), Any, Any}

function _refuse_simulation()
    throw(
        ArgumentError(
            "Mooncake cannot differentiate a simulation. A `loglikelihood` that has to " *
                "simulate (a model with interventions, say) is a noisy estimate with no " *
                "useful gradient: fit it with a sampler that needs only likelihood values, " *
                "such as `MH()`."
        )
    )
end

Mooncake.frule!!(::Dual{typeof(Core.kwcall)}, args::Vararg{Dual, 7}) = _refuse_simulation()
Mooncake.frule!!(::Dual{typeof(EpiBranch._take_pooled!)}, ::Dual) = _refuse_simulation()
Mooncake.frule!!(::Dual{typeof(EpiBranch._count_advance!)}, ::Dual, ::Dual) = _refuse_simulation()
Mooncake.rrule!!(::CoDual{typeof(EpiBranch._count_advance!)}, ::CoDual, ::CoDual) = _refuse_simulation()
Mooncake.rrule!!(::CoDual{typeof(Core.kwcall)}, args::Vararg{CoDual, 7}) = _refuse_simulation()

end
