# ── Mass-action infection layer and likelihood ───────────────────────
#
# `HomogeneousProcess` and `MixingProcess` simulate mass action on the race:
# every pair of members meets at a constant rate set by their two mixing groups,
# so each pair's contact interval is exponential. The pairwise likelihood over
# the clique of members is the exact density of that race, which makes
# `simulate → loglikelihood` a round trip as for households and networks.

"""
    MassActionInfections(group, infection_time, infectious_time, removal_time, is_index;
                         followup_end = Inf, host_times = (;), seeded = nothing)

Outbreak data for the pairwise likelihood on a [`HomogeneousProcess`](@ref) or
[`MixingProcess`](@ref): for each person, their mixing `group` (the tuple of
their `mixing_by` attribute values, `()` for everyone under homogeneous
mixing), when they were infected, when their infectious period started and
ended, and whether they were an initial case. Every member of the population
is each other's possible infector. The other fields are as described for
[`InfectionLayer`](@ref). Read one from a simulation with
[`mass_action_infections`](@ref).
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

# Everyone can infect everyone: one household-like group.
contact_structure(d::MassActionInfections) = ones(Int, length(d))
seeded_hosts(d::MassActionInfections) = d.seeded

"""
    mass_action_infections(state, model::ModelSpec{<:Union{HomogeneousProcess, MixingProcess}};
                           followup_end = Inf, host_times = ()) -> MassActionInfections
    mass_action_infections(state, process) -> MassActionInfections

Collect who was infected when from an outbreak simulated from `model` (infection
times, start and end of each infectious period, initial cases and mixing
groups), in the form the pairwise likelihood needs. The infectious periods are
the ones the simulation used, as described for [`InfectionLayer`](@ref), and
the event times that the model's interventions need (see
[`susceptibility_host_times`](@ref)) are recorded as well. `host_times` names
further per-person event times to record. A bare process is accepted too (its
infectious period starts at `:infection`, and it has no interventions).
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

Log-likelihood of outbreak data under the model's mass-action contacts, each pair
meeting at the model's rate (`β/N` for a [`HomogeneousProcess`](@ref)), scaled by
its calendar where it has one. Initial cases are conditioned on. For a
`ModelSpec`, every component must declare [`infection_likelihood_compatible`](@ref)
and `susceptibility` is the interventions of the model, so a vaccination is
evaluated from the immunity times [`mass_action_infections`](@ref) recorded.

A [`HomogeneousProcess`](@ref) with a fixed `transmission_rate` is evaluated as
a [`MassActionHazard`](@ref), in time linear in the population. Any other model
is evaluated over every pair of members, which costs the number of infected
members times the population size, so it suits small populations.
"""
function Distributions.loglikelihood(
        data::MassActionInfections, model::HomogeneousProcess;
        susceptibility = nothing
    )
    N = model.population_size
    length(data) == N || _population_mismatch(length(data), N)
    return _homogeneous_loglik(data, model.transmission_rate, N, susceptibility)
end

# A fixed β is the mass-action hazard over a structure with no pairs.
function _homogeneous_loglik(data, β::Real, N, susceptibility)
    hazard = MassActionHazard(; transmission_rate = β, population_size = N)
    layout = compile_contact_pairs(
        collect(1:N), data.is_index, .!isnan.(data.infection_time);
        external_hazard = hazard, seeded = data.seeded
    )
    return pairwise_surv_loglik(
        Exponential(1.0), data, layout; external_hazard = hazard, susceptibility
    )
end

# A calendar schedule stands for β itself, over every pair at 1/N.
function _homogeneous_loglik(data, schedule, N, susceptibility)
    return _clique_loglik(data, (_, _) -> 1 / N, schedule, susceptibility)
end

function Distributions.loglikelihood(
        data::MassActionInfections, model::MixingProcess;
        susceptibility = nothing
    )
    length(data) == population_size(model) ||
        _population_mismatch(length(data), population_size(model))
    return _clique_loglik(data, model.rate, model.calendar, susceptibility)
end

function Distributions.loglikelihood(
        data::MassActionInfections,
        model::ModelSpec{<:Union{HomogeneousProcess, MixingProcess}}
    )
    validate_infection_likelihood(model)
    return loglikelihood(data, model.process; susceptibility = model.interventions)
end

function _population_mismatch(n, N)
    throw(ArgumentError("the data has $n people but the model's population has $N"))
end

# Every ordered pair of members, each at the rate of its two groups.
function _clique_loglik(data, rate, calendar, susceptibility)
    kernel = PairKernel(
        (_, source, target) -> Exponential(inv(rate(source, target)));
        state = data.group, calendar
    )
    return pairwise_surv_loglik(kernel, data; susceptibility)
end
