# ── Susceptibility effects ───────────────────────────────────────────

"""
    HazardScaling(start, factor, duration = Inf)

A change in one person's risk of infection from a given day, such as protection
from a vaccine: from day `start` on, every hazard of infection they face, from
each possible infector and from the community alike, is multiplied by
`factor`. `factor` is a non-negative number, or a function `dt -> Real` of the
days since `start` for protection that changes over time, such as waning.
Before `start` the hazard is unchanged, and so it is from `start + duration` on:
the protection lasts `duration` days (default `Inf`, it does not end).

One component of what [`susceptibility_components`](@ref
EpiBranch.susceptibility_components) returns.
"""
struct HazardScaling{S <: Real, F, D <: Real}
    start::S
    factor::F
    duration::D
    function HazardScaling(start::S, factor::F, duration::D = Inf) where {S <: Real, F, D <: Real}
        _check_scaling_factor(factor)
        duration < -floatmin(Float64) && throw(
            ArgumentError("a hazard scaling duration must be non-negative, got $duration")
        )
        return new{S, F, D}(start, factor, duration)
    end
end

function _check_scaling_factor(factor::Union{AbstractFloat, Integer, Rational})
    factor >= 0 || _negative_scaling_factor(factor)
    return nothing
end
# An AD number at zero compares by the sign of its derivative, so `factor < 0`
# would reject a factor of exactly zero that is being differentiated, such as
# `1 - leaky_efficacy` at leaky_efficacy 1. A threshold just below zero tests the value alone.
function _check_scaling_factor(factor::Real)
    factor < -floatmin(Float64) && _negative_scaling_factor(factor)
    return nothing
end
_check_scaling_factor(factor) = nothing
function _negative_scaling_factor(factor)
    throw(ArgumentError("a hazard scaling factor must be non-negative, got $factor"))
end

_scaling_at(factor::Real, dt) = factor
# A function factor is checked at each value it returns, since no single value
# stands for it when it is built.
function _scaling_at(factor, dt)
    value = factor(dt)
    _check_scaling_factor(value)
    return value
end

"""
    susceptibility_components(effect, host) -> components or nothing

How an intervention such as vaccination changes one person's risk of infection
in the pairwise likelihood (the `susceptibility` keyword of
[`pairwise_surv_loglik`](@ref)). `host` is a [`LayerHost`](@ref): the person's
`id`, `infection_time`, and the recorded event times under `host.state`.

It returns `nothing`, the default, when `effect` leaves the person's risk
unchanged. Otherwise it returns `weight => modifier` pairs, each modifier a
[`HazardScaling`](@ref EpiBranch.HazardScaling) or `nothing` (no change), with
weights that are probabilities summing to one. The person's likelihood
contribution is the weighted mixture of the likelihood of their escapes and
infection under each modifier. One component describes an effect every
exposure shares; several describe an unobserved state drawn once per person
that then governs all their exposures together.

For a vaccination's `VaccineEffect` this is the protected person's component,
`1 => HazardScaling(τ, 1 - leaky_efficacy)` from the person's immunity time `τ`
(with `leaky_waning`, the factor is `dt -> 1 - leaky_efficacy * leaky_waning(dt)`, and
with `all_or_nothing_duration` the scaling ends after the person's duration).
With `all_or_nothing_efficacy < 1`, every weight is multiplied by that share and
a component `1 - all_or_nothing_efficacy => nothing` is added: a person the dose
does not protect is not protected. With `leaky_efficacy = 1` and
`all_or_nothing_efficacy = e` this is an all-or-nothing vaccine: weight `e` on
full protection and `1 - e` on none. A `Distribution` for `leaky_efficacy` or
`all_or_nothing_duration` is integrated over: a discrete one as a finite sum, with a
component for each value, and a continuous one by quadrature (QuadGK),
which ForwardDiff can differentiate. A function has no law to integrate and is
refused.
The immunity time is read from `:immunity_time` (`:immunity_time_<label>`
for a labelled dose), and a person without one is unchanged. Every
`AbstractVaccination` returns its `VaccineEffect`'s answer, and an
`InterventionWrapper` that of the intervention it wraps.

For a collection, such as a model's interventions, the one non-`nothing`
answer among them is used, and an `ArgumentError` is raised if more than one
changes the same person. To support a new kind of effect, define a method for
it and [`susceptibility_host_times`](@ref EpiBranch.susceptibility_host_times)
for the event times it reads. An effect on a person's infectiousness is declared
with [`infectiousness_scaling`](@ref EpiBranch.infectiousness_scaling).
"""
susceptibility_components(effect, host) = nothing

function susceptibility_components(components::Union{Tuple, AbstractVector}, host)
    found = nothing
    for component in components
        mixture = susceptibility_components(component, host)
        mixture === nothing && continue
        found === nothing || throw(
            ArgumentError(
                "more than one composed component modifies the susceptibility of " *
                    "host $(host.id); define `susceptibility_components` for a single " *
                    "effect combining them"
            )
        )
        found = mixture
    end
    return found
end

"""
    infectiousness_scaling(effect, host) -> HazardScaling or nothing

How an intervention such as vaccination changes the hazard one person exerts on
others in the pairwise likelihood (the `susceptibility` keyword of
[`pairwise_surv_loglik`](@ref), which takes the same effect). `host` is a
[`LayerHost`](@ref), as for [`susceptibility_components`](@ref
EpiBranch.susceptibility_components). It returns `nothing`, the default, when
`effect` leaves the person's infectiousness unchanged, and otherwise a
[`HazardScaling`](@ref EpiBranch.HazardScaling): from day `start`, every hazard
the person exerts on any other, through every route, is multiplied by `factor`,
until `start + duration`.

For a vaccination's `VaccineEffect` this is
`HazardScaling(τ, 1 - infectiousness_efficacy)` from the person's immunity time
`τ`, with `leaky_waning` as in `susceptibility_components`. It applies to every
vaccinated infector once immune, whether or not the vaccine protected them
against infection, and `all_or_nothing_duration` does not end it. A value drawn
from a distribution or a function is shared by all the people the infector
could infect, and the likelihood does not factorise over those people. A
`VaccineEffect` with a positive `infectiousness_efficacy` that is not a number
is therefore refused. An effect of your own that answers
for infectiousness defines a method, and
[`susceptibility_host_times`](@ref EpiBranch.susceptibility_host_times) for the
event times it reads. For a collection, the one non-`nothing` answer among them
is used, and an `ArgumentError` is raised if more than one changes the same
person.
"""
infectiousness_scaling(effect, host) = nothing

function infectiousness_scaling(components::Union{Tuple, AbstractVector}, host)
    found = nothing
    for component in components
        scaling = infectiousness_scaling(component, host)
        scaling === nothing && continue
        found === nothing || throw(
            ArgumentError(
                "more than one composed component modifies the infectiousness of " *
                    "host $(host.id); define `infectiousness_scaling` for a single " *
                    "effect combining them"
            )
        )
        found = scaling
    end
    return found
end

function infectiousness_scaling(effect::VaccineEffect, host)
    e = effect.infectiousness_efficacy
    e isa Union{AbstractFloat, Integer, Rational} && e == 0 && return nothing
    τ = get(host.state, _immunity_time_key(effect.dose_label), Inf)
    isfinite(τ) || return nothing
    _unshared_infectiousness(effect)
    return HazardScaling(τ, _leaky_factor(_fitted_infectiousness(e), effect.leaky_waning))
end

# An effect of your own that blocks onward transmission must say how the
# likelihood scales the infector's hazard: leaving it at the default would fit
# the model as if the vaccine did nothing to infectiousness.
function infectiousness_scaling(effect::AbstractVaccineEffect, host)
    _blocks_onward_by_hook(effect) && throw(
        ArgumentError(
            "the effect $(nameof(typeof(effect))) defines `blocked_onward_probability` " *
                "but has no `infectiousness_scaling` method, so a likelihood cannot " *
                "evaluate it. Define `EpiBranch.infectiousness_scaling(effect::" *
                "$(nameof(typeof(effect))), host)` returning a `HazardScaling`, or " *
                "`nothing` if it does not act on infectiousness"
        )
    )
    return nothing
end

function _blocks_onward_by_hook(effect::AbstractVaccineEffect)
    method = which(blocked_onward_probability, Tuple{typeof(effect), Any, Any})
    return method.sig != Tuple{typeof(blocked_onward_probability), AbstractVaccineEffect, Any, Any}
end

function infectiousness_scaling(v::AbstractVaccination, host)
    return infectiousness_scaling(vaccine_effect(v), host)
end

# The value drawn for an infector from a distribution or a function is one
# unobserved state shared by everyone they could infect. A mixture over it
# cannot be taken one susceptible at a time. The likelihood therefore takes
# the infectiousness protection only as a number, which applies to every
# vaccinated infector whether or not the vaccine protected them.
function _unshared_infectiousness(effect::VaccineEffect)
    effect.infectiousness_efficacy isa Real && return nothing
    throw(
        ArgumentError(
            "the likelihood takes `infectiousness_efficacy` only as a number: a " *
                "value drawn from a distribution or a function for a vaccinated " *
                "person is shared by everyone they could infect, so it cannot be " *
                "summed over one susceptible at a time. Simulate instead, or fit " *
                "with `infectiousness_efficacy` fixed at 0"
        )
    )
end

_fitted_infectiousness(e::Real) = _fitted_value_named(e, "infectiousness_efficacy")
function _fitted_value_named(value, name)
    (value < -floatmin(Float64) || value > 1 + eps(Float64)) && throw(
        ArgumentError("a vaccine's $name must lie in [0, 1], got $value")
    )
    return value
end

function susceptibility_components(effect::VaccineEffect, host)
    τ = get(host.state, _immunity_time_key(effect.dose_label), Inf)
    isfinite(τ) || return nothing
    components = _protected_components(effect, τ)
    return _with_share(components, effect.all_or_nothing_efficacy)
end

# An effect of your own reaches a likelihood only through a method written for
# it, since nothing says how its blocks scale a hazard.
function susceptibility_components(effect::AbstractVaccineEffect, host)
    throw(
        ArgumentError(
            "the effect $(nameof(typeof(effect))) has no `susceptibility_components` " *
                "method, so a likelihood cannot evaluate it. Define " *
                "`EpiBranch.susceptibility_components(effect::$(nameof(typeof(effect))), host)` " *
                "returning `weight => HazardScaling` pairs"
        )
    )
end

# Whether the vaccine protects a person is drawn once per person, before
# anything else, and governs every exposure they face, so the escape from all
# infectors sits inside the mixture. A person the dose does not protect has no
# protection.
_with_share(components, share) = components
# A plain 1 leaves the components as they are. An AD number at 1 still carries a
# derivative with respect to the share, so it gets its weights.
_is_one(r::Union{AbstractFloat, Integer, Rational}) = r == 1
_is_one(r) = false
function _with_share(components, share::Real)
    _is_one(share) && return components
    weighted = map(c -> (share * first(c)) => last(c), components)
    return (weighted..., (1 - share) => nothing)
end

function susceptibility_components(v::AbstractVaccination, host)
    return susceptibility_components(vaccine_effect(v), host)
end

# The components of a protected person: a hazard scaling from their immunity
# time `τ`, with their leaky efficacy and the duration of their protection
# each over its law. A number is one value; a discrete law is a component for
# each of its values; a continuous law is integrated over, inside the
# component that holds it.
function _protected_components(effect::VaccineEffect, τ)
    waning = effect.leaky_waning
    return _over(
        effect.leaky_efficacy, :leaky_efficacy, nothing,
        x -> _over(
            effect.all_or_nothing_duration, :all_or_nothing_duration, τ,
            duration -> (1 => HazardScaling(τ, _leaky_factor(x, waning), duration),)
        )
    )
end

_leaky_factor(x, ::Nothing) = 1 - x
_leaky_factor(x, waning) = dt -> 1 - x * waning(dt)

# `build(value)` gives the components for a value of the law `law`. `truncate`
# is the day the law's variable is measured from when it is a duration, so that
# its integral stops at the end of the person's follow-up, and `nothing` for a
# parameter that is not.
_over(value::Real, name, truncate, build) = build(_fitted_value(value, name))
function _over(law::DiscreteUnivariateDistribution, name, truncate, build)
    _check_law_support(law, name)
    isfinite(maximum(law)) || throw(
        ArgumentError(
            "`$name` is a discrete distribution with unbounded support; the " *
                "likelihood sums over a finite set of values, so give it one that is bounded"
        )
    )
    return Tuple(
        (pdf(law, v) * first(c)) => last(c)
            for v in support(law) for c in build(_fitted_value(v, name))
    )
end
function _over(law::ContinuousUnivariateDistribution, name, truncate, build)
    _check_law_support(law, name)
    return (1 => IntegratedScaling(law, v -> _as_modifier(build(v)), truncate),)
end
function _over(law, name, truncate, build)
    throw(
        ArgumentError(
            "`$name` must be a number or a Distribution for the likelihood, got " *
                "$(typeof(law)); a function draws a value per vaccinated individual in " *
                "simulation and has no law to integrate. Pass a `Distribution` to fit it"
        )
    )
end

# A value of `leaky_efficacy` is a probability and a duration is not negative.
function _fitted_value(value, name)
    name === :leaky_efficacy && return _fitted_efficacy(value)
    value < -floatmin(Float64) && throw(
        ArgumentError("`$name` must not be negative, got $value")
    )
    return value
end

function _check_law_support(law, name)
    lo = _support_bound(minimum, law)
    hi = _support_bound(maximum, law)
    if name === :leaky_efficacy
        (lo !== nothing && hi !== nothing && 0 <= lo && hi <= 1) || throw(
            ArgumentError("`leaky_efficacy` must have support within [0, 1], got $law")
        )
    else
        (lo !== nothing && lo >= 0) || throw(
            ArgumentError("`$name` must have non-negative support, got $law")
        )
    end
    return nothing
end

# A weighted finite sum of modifiers, the unobserved state drawn once per person
# inside a continuous mixture.
struct FiniteMixture{C}
    components::C
end

# A continuous mixture of modifiers: `build(x)` is the modifier for the value
# `x` of `law`, integrated against the law's density. `start` is set when `x`
# is a duration measured from that day.
struct IntegratedScaling{L, F, S}
    law::L
    build::F
    start::S
end

# A component list with one weight-1 component is that component's modifier;
# several are a finite mixture of them.
function _as_modifier(components)
    length(components) == 1 && _is_one(first(first(components))) && return last(first(components))
    return FiniteMixture(components)
end

# The probability of a number in [0, 1] for the likelihood: one population-level
# value, drawn per person in simulation, whose law the caller can pass instead.
function _fitted_efficacy(leaky_efficacy::Union{AbstractFloat, Integer, Rational})
    0 <= leaky_efficacy <= 1 || _efficacy_out_of_range(leaky_efficacy)
    return leaky_efficacy
end
# An AD number at a bound compares by the sign of its derivative, as for a
# scaling factor, so thresholds just outside [0, 1] test the value alone.
function _fitted_efficacy(leaky_efficacy::Real)
    (leaky_efficacy < -floatmin(Float64) || leaky_efficacy > 1 + eps(Float64)) &&
        _efficacy_out_of_range(leaky_efficacy)
    return leaky_efficacy
end
function _efficacy_out_of_range(leaky_efficacy)
    throw(ArgumentError("a vaccine's leaky_efficacy must lie in [0, 1], got $leaky_efficacy"))
end

"""
    susceptibility_host_times(component) -> Tuple of Symbols

The event times (keys of `individual.state`) that `component`'s
[`susceptibility_components`](@ref EpiBranch.susceptibility_components) reads,
such as a vaccinee's immunity time. `household_infections` and
`network_infections` record them in the infection record's `host_times`
whenever the model includes `component`. The default is `()`. An
`AbstractVaccination` reads its dose's immunity time, and an
`InterventionWrapper` the times of the intervention it wraps.
"""
susceptibility_host_times(component) = ()
function susceptibility_host_times(v::AbstractVaccination)
    return (_immunity_time_key(dose_label(v)),)
end

# The host times an infection layer read out of a `state` simulated from
# `model` records: those the caller names, and those the model's composed
# components read.
function _layer_host_time_keys(model::ModelSpec, host_times)
    return unique(
        Symbol[
            collect(Symbol, host_times);
            [key for component in model.interventions for key in susceptibility_host_times(component)];
            _removal_gap_keys(model);
            first.(_leaky_gap_keys(model))
        ]
    )
end

# Every stretch under `keys` merged into one column, sorted and disjoint, as
# a host removed by either of two removals is removed.
function _merged_gap_column(columns, keys, individuals)
    return map(eachindex(individuals)) do i
        stretches = mapreduce(
            key -> coalesce(columns[key][i], _NO_STRETCHES), vcat, keys;
            init = _NO_STRETCHES
        )
        return merge_stretches(stretches)
    end
end

"""
    layer_host_times(state::SimulationState, model::ModelSpec, host_times)

The named per-host time columns an infection layer reads out of a simulated
`state`: those named in `host_times` plus the removal stretches of `model`'s
interventions, under `EpiBranch.REMOVAL_STRETCHES_KEY` for the completely
blocking removals (merged into one column) and `EpiBranch.LEAKY_REMOVAL_STRETCHES_KEY`
for the leaky ones (merged into another, apart, so the likelihood can tell them
apart; see [`removal_block_probability`](@ref EpiBranch.removal_block_probability)).
A host removed by either of two removals of the same kind is removed, so each
merge is a union. A layer built without these columns is evaluated as if nothing
were ever removed, so a structure whose layer holds host times passes them on
under those keys. Calls [`validate_removal_gap_keys`](@ref
EpiBranch.validate_removal_gap_keys) first.
"""
function layer_host_times(state::SimulationState, model::ModelSpec, host_times)
    validate_removal_gap_keys(state, model)
    columns = _host_time_columns(state, _layer_host_time_keys(model, host_times))
    gap_keys = _removal_gap_keys(model)
    leaky_keys = _leaky_gap_keys(model)
    result = columns
    if !isempty(gap_keys)
        merged = _merged_gap_column(columns, gap_keys, individuals(state))
        result = merge(result, NamedTuple{(REMOVAL_STRETCHES_KEY,)}((merged,)))
    end
    if !isempty(leaky_keys)
        leaks = unique(last.(leaky_keys))
        length(leaks) == 1 || throw(
            ArgumentError(
                "composing more than one leaky removal with a different " *
                    "surviving fraction ($leaks) in one model is not yet " *
                    "supported by the pairwise likelihood"
            )
        )
        merged = _merged_gap_column(columns, first.(leaky_keys), individuals(state))
        leak = leaks[1]
        tagged = [[(a, b, leak) for (a, b) in host] for host in merged]
        result = merge(result, NamedTuple{(LEAKY_REMOVAL_STRETCHES_KEY,)}((tagged,)))
    end
    return result
end

"""
    validate_infection_likelihood(model::ModelSpec)

Throw an `ArgumentError` unless the attributes, progression and every
intervention of `model` declare [`infection_likelihood_compatible`](@ref). A
`loglikelihood` method for an [`InfectionLayer`](@ref) calls it before evaluating,
since the likelihood would otherwise take no account of an effect it cannot
represent.
"""
function validate_infection_likelihood(model::ModelSpec)
    for component in (model.attributes, model.progression, model.interventions)
        infection_likelihood_compatible(component) && continue
        throw(
            ArgumentError(
                "infection-layer likelihood cannot represent all effects of " *
                    "$(typeof(component)). Use pairwise_surv_loglik with an explicit " *
                    "effective kernel (and external_hazard where needed), or define " *
                    "infection_likelihood_compatible for an external component whose " *
                    "effects are fully represented by the layer's infectious windows."
            )
        )
    end
    return nothing
end
