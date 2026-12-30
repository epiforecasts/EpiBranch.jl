module EpiBranchEnzymeExt

using EpiBranch: EpiBranch
using Enzyme: Annotation, Const, EnzymeRules

for f in EpiBranch._MODEL_CHECKS
    @eval EnzymeRules.inactive(::typeof($f), args...) = nothing
end

# Symbol and Bool lookups with no derivative. Left active, Enzyme on
# Julia 1.10 reports their constant result as stored into a differentiable value.
EnzymeRules.inactive(::typeof(EpiBranch._resolved_key), args...) = nothing
EnzymeRules.inactive(::typeof(EpiBranch._reporting_closed_form_readable), args...) = nothing
EnzymeRules.inactive(::typeof(EpiBranch.has_single_type_law), args...) = nothing
EnzymeRules.inactive(::typeof(EpiBranch._has_closed_form_law), args...) = nothing
EnzymeRules.inactive(::typeof(EpiBranch._has_exact_chain_size), args...) = nothing
EnzymeRules.inactive(::typeof(EpiBranch._probing_closed_form), args...) = nothing
EnzymeRules.inactive(::typeof(EpiBranch._campaigns_readable), args...) = nothing

function _refuse_simulation()
    throw(
        ArgumentError(
            "this likelihood is estimated by simulation, which Enzyme cannot " *
                "differentiate in reverse mode; use a model with a closed-form " *
                "likelihood, or forward mode"
        )
    )
end

for f in (EpiBranch._simulated_chain_length_loglik,)
    @eval begin
        function EnzymeRules.augmented_primal(
                config::EnzymeRules.RevConfig, ::Const{typeof($f)}, ::Type, args::Annotation...
            )
            return _refuse_simulation()
        end
        function EnzymeRules.reverse(
                config::EnzymeRules.RevConfig, ::Const{typeof($f)}, dret, tape, args::Annotation...
            )
            return _refuse_simulation()
        end
    end
end

# Enzyme differentiates `gamma_inc` only in its second argument and returns zero
# for the shape. The derivatives for a `Gamma` delay with a fitted shape are defined here.
EnzymeRules.@easy_rule(
    EpiBranch._gamma_cdf(k::Real, θ::Real, x::Real),
    @setup(
        z = x / θ, f = x > 0 ? exp((k - 1) * log(z) - z - EpiBranch.loggamma(k)) / θ : zero(z),
    ),
    (x > 0 ? EpiBranch._gamma_cdf_shape_partial(k, z) : zero(z), -z * f, f)
)

end
