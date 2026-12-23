"""
    MassActionInfections(group, infection_time, infectious_time, removal_time, is_index;
                         followup_end = Inf, host_times = (;), seeded = nothing)

Outbreak data for a [`HomogeneousProcess`](@ref) or [`MixingProcess`](@ref):
each person's mixing `group` (the tuple of their `mixing_by` values, `()` under
homogeneous mixing), infection time, infectious period and whether they were an
initial case. The other fields are as for [`InfectionLayer`](@ref).
"""
struct MassActionInfections{
        T <: Real, H <: NamedTuple, VG <: AbstractVector,
        VT <: AbstractVector, VF <: AbstractVector, VR <: AbstractVector,
        VB <: AbstractVector, VS <: AbstractVector,
    } <: InfectionLayer
    group::VG
    infection_time::VT
    infectious_time::VF
    removal_time::VR
    is_index::VB
    community_end::T
    followup_end::T
    host_times::H
    seeded::VS
end

function MassActionInfections(
        group, infection_time, infectious_time, removal_time, is_index;
        followup_end = Inf, host_times = (;), seeded = nothing
    )
    fields = infection_layer_fields(
        length(group), infection_time, infectious_time, removal_time, is_index;
        community_end = Inf, followup_end, host_times, seeded
    )
    return MassActionInfections(collect(group), fields...)
end

Base.length(d::MassActionInfections) = length(d.group)

contact_structure(d::MassActionInfections) = ones(Int, length(d))
seeded_hosts(d::MassActionInfections) = d.seeded

"""
    mass_action_infections(state, model::ModelSpec{<:Union{HomogeneousProcess, MixingProcess}};
                           followup_end = Inf, host_times = ()) -> MassActionInfections
    mass_action_infections(state, process) -> MassActionInfections

Read an outbreak simulated from `model` into a [`MassActionInfections`](@ref),
recording the event times needed by the interventions of the model (see
[`susceptibility_host_times`](@ref)) and any further `host_times`. A bare
process is accepted too, with no interventions.
"""
function mass_action_infections(
        state::SimulationState,
        model::ModelSpec{<:Union{HomogeneousProcess, MixingProcess}};
        followup_end = Inf, host_times = ()
    )
    mixing_by = _mixing_keys(model.process)
    group = [
        Tuple(get(ind.state, k, missing) for k in mixing_by)
            for ind in individuals(state)
    ]
    columns = infection_layer_columns(state, model)
    return MassActionInfections(
        group, columns...; followup_end,
        host_times = layer_host_times(state, model, host_times),
        seeded = seeded_column(state)
    )
end

function mass_action_infections(
        state::SimulationState, process::Union{HomogeneousProcess, MixingProcess};
        kwargs...
    )
    return mass_action_infections(state, ModelSpec(process); kwargs...)
end

_mixing_keys(::HomogeneousProcess) = ()
_mixing_keys(m::MixingProcess) = m.mixing_by

"""
    loglikelihood(data::MassActionInfections, model::HomogeneousProcess;
                  susceptibility = nothing) -> Real
    loglikelihood(data::MassActionInfections, model::MixingProcess;
                  susceptibility = nothing) -> Real
    loglikelihood(data::MassActionInfections, model::ModelSpec{<:Union{HomogeneousProcess, MixingProcess}}) -> Real

Log-likelihood of outbreak data under mass-action contacts, conditioning on the
initial cases. For a `ModelSpec`, every component must declare
[`infection_likelihood_compatible`](@ref) and the interventions of the model are
passed as `susceptibility`.

A [`HomogeneousProcess`](@ref) without a `calendar` is evaluated as
a [`MassActionHazard`](@ref), in time linear in the population, unless the
outbreak has an isolation that ends or leaks, or an infector whose
infectiousness is scaled (such as by a vaccine's `infectiousness_efficacy`).
Any other model is evaluated over every pair of members, at a cost of the
number of infected members times the population size.
"""
function Distributions.loglikelihood(
        data::MassActionInfections, model::HomogeneousProcess;
        susceptibility = nothing
    )
    N = model.population_size
    length(data) == N || _population_mismatch(length(data), N)
    _refuse_introductions(model)
    if model.calendar !== nothing
        return _clique_loglik(
            data, (_, _) -> model.transmission_rate / N, model.calendar, susceptibility
        )
    end
    _schedule_is_exact(data, susceptibility) ||
        return _clique_loglik(
        data, (_, _) -> model.transmission_rate / N, nothing, susceptibility
    )
    return _homogeneous_loglik(data, model.transmission_rate, N, susceptibility)
end

# The population-wide count of infectious people reads each person's infectious
# and removal times only. It misses a removal that lets go, a leaky one, and an
# infector whose infectiousness is scaled, so those go to the pairwise route.
function _schedule_is_exact(data, susceptibility)
    gaps = _removal_gaps(data)
    if gaps !== nothing
        for i in eachindex(data.infection_time)
            any(s -> isfinite(s[2]), _host_stretches(gaps, i)) && return false
            isempty(_host_leaky_stretches(gaps, i)) || return false
        end
    end
    susceptibility === nothing && return true
    for i in eachindex(data.infection_time)
        isnan(data.infection_time[i]) && continue
        infectiousness_scaling(susceptibility, _layer_host(data, i)) === nothing ||
            return false
    end
    return true
end

function _homogeneous_loglik(data, β, N, susceptibility)
    hazard = MassActionHazard(; transmission_rate = β, population_size = N)
    layout = compile_contact_pairs(
        collect(1:N), data.is_index, .!isnan.(data.infection_time);
        external_hazard = hazard, seeded = data.seeded
    )
    return pairwise_surv_loglik(
        Exponential(1.0), data, layout; external_hazard = hazard, susceptibility
    )
end

function Distributions.loglikelihood(
        data::MassActionInfections, model::MixingProcess;
        susceptibility = nothing
    )
    length(data) == population_size(model) ||
        _population_mismatch(length(data), population_size(model))
    _refuse_introductions(model)
    return _clique_loglik(data, model.rate, model.calendar, susceptibility)
end

function Distributions.loglikelihood(
        data::MassActionInfections,
        model::ModelSpec{<:Union{HomogeneousProcess, MixingProcess}}
    )
    validate_infection_likelihood(model)
    return loglikelihood(data, model.process; susceptibility = model.interventions)
end

function _refuse_introductions(model)
    isempty(introductions(model)) || throw(
        ArgumentError(
            "the mass-action likelihood does not apply `introductions`: " *
                "build the model without them"
        )
    )
    return nothing
end

function _population_mismatch(n, N)
    throw(ArgumentError("the data has $n people but the model's population has $N"))
end

function _clique_loglik(data, rate, calendar, susceptibility)
    kernel = PairKernel(
        (_, source, target) -> Exponential(inv(rate(source, target)));
        state = data.group, calendar
    )
    return pairwise_surv_loglik(kernel, data; susceptibility)
end
