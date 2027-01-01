# ── Network pairwise survival likelihood ─────────────────────────────
#
# Network methods for EpiBranch's pairwise survival likelihood. The density, its
# compiled pair layout and the community hazard term work for any contact
# structure and live in EpiBranch. A network supplies its adjacency as the
# contact structure: a node's possible infectors are its in-neighbours. The
# Sellke race in `network_simulate.jl` is the exact generative model of this
# likelihood, which makes `simulate → loglikelihood` an exact round trip.

"""
    NetworkInfections(contacts, infection_time, infectious_time, removal_time, is_index;
                      community_end = Inf, followup_end = Inf, host_times = (;), seeded = nothing)

Network outbreak data for the pairwise likelihood: for each person, when they
were infected, when their infectious period started and ended, and whether
they were infected from outside the network. `contacts[i]` lists the people
`i` can infect, as for [`NetworkProcess`](@ref), and a person's possible
infectors are those who list them. The per-person vectors, `community_end`,
`followup_end` and `host_times` are as described for [`InfectionLayer`](@ref).
`seeded`, a mask like `is_index`, marks chosen initial cases, which the
likelihood conditions on even when a community hazard explains every other
infection. Read one from a simulation with [`infections`](@ref), or build it from
data, imputing unobserved infection times in inference.
"""
struct NetworkInfections{
        T <: Real, H <: NamedTuple, C <: AbstractVector{<:AbstractVector},
        VT <: AbstractVector, VF <: AbstractVector, VR <: AbstractVector,
        VB <: AbstractVector, VS <: AbstractVector,
    } <: InfectionLayer
    contacts::C
    infection_time::VT
    infectious_time::VF
    removal_time::VR
    is_index::VB
    community_end::T
    followup_end::T
    host_times::H
    seeded::VS
end

function NetworkInfections(
        contacts::AbstractVector{<:AbstractVector{<:Integer}},
        infection_time, infectious_time, removal_time, is_index; community_end = Inf,
        followup_end = Inf, host_times = (;), seeded = nothing
    )
    fields = infection_layer_fields(
        length(contacts), infection_time, infectious_time,
        removal_time, is_index; community_end, followup_end, host_times, seeded
    )
    return NetworkInfections(contacts, fields...)
end

Base.length(d::NetworkInfections) = length(d.contacts)

# A node's possible infectors are the nodes that list it as a contact.
contact_structure(d::NetworkInfections) = d.contacts
seeded_hosts(d::NetworkInfections) = d.seeded

function infections(
        state::SimulationState,
        model::ModelSpec{<:NetworkProcess}; community_end = _community_end(model.process),
        followup_end = Inf, host_times = ()
    )
    _has_mixing(model.process) &&
        return _mixing_infections(state, model, community_end, followup_end, host_times)
    adjacency = model.process.adjacency
    n = length(adjacency)
    length(individuals(state)) == n || throw(
        ArgumentError(
            "the state has $(length(individuals(state))) individuals but the network " *
                "has $n nodes"
        )
    )
    columns = infection_layer_columns(state, model)
    return NetworkInfections(
        adjacency, columns...; community_end, followup_end,
        host_times = layer_host_times(state, model, host_times),
        seeded = seeded_column(state)
    )
end

"""
    loglikelihood(data::NetworkInfections, model::NetworkProcess;
                  condition_on = RecruitedIndex(), susceptibility = nothing,
                  layout = nothing) -> Real
    loglikelihood(data::NetworkInfections, model::ModelSpec{<:NetworkProcess};
                  condition_on = RecruitedIndex(), layout = nothing) -> Real

Log-likelihood of network outbreak data under `model`'s contact interval and
community hazard, conditioning on index cases according to `condition_on`:
`pairwise_surv_loglik(model.edge_kernel, data, layout; external_hazard,
susceptibility)`, with the rate of the model's [`IntroductionHazard`](@ref) as
`external_hazard`.
The likelihood treats the contact interval as continuous and refuses a bare discrete kernel. A discrete law inside a function, or a kernel folded around a `calendar`, is invisible to it and is evaluated as a density.
A per-contact kernel must be parallel to `data.contacts`. For a `ModelSpec`,
`susceptibility` is the interventions of the model, so a vaccination in the model
is evaluated from the immunity times [`infections`](@ref) recorded.
`layout`, as for the household likelihood, is a layout built once with
[`compile_contact_pairs`](@ref) and the `external_hazard` of the model;
`condition_on` is then ignored.
"""
function Distributions.loglikelihood(
        data::NetworkInfections, model::NetworkProcess;
        condition_on::ConditionOn = RecruitedIndex(), susceptibility = nothing,
        layout::Union{Nothing, ContactPairsLayout} = nothing
    )
    _refuse_background(model)
    _has_mixing(model) && throw(
        ArgumentError(
            "the data of a NetworkProcess with `mixing` lists contacts on two routes: " *
                "read it with `infections(state, model)`, which gives a `RoutedInfections`"
        )
    )
    model.edge_kernel isa DiscreteUnivariateDistribution && throw(
        ArgumentError(
            "the likelihood treats the contact interval as continuous; a discrete " *
                "kernel such as $(nameof(typeof(model.edge_kernel))) can be simulated " *
                "but not evaluated"
        )
    )
    if layout === nothing
        layout = compile_contact_pairs(
            data; external_hazard = _external_hazard(model), condition_on
        )
    end
    return pairwise_surv_loglik(
        model.edge_kernel, data, layout;
        external_hazard = _external_hazard(model), susceptibility
    )
end

function Distributions.loglikelihood(
        data::NetworkInfections,
        model::ModelSpec{<:NetworkProcess};
        condition_on::ConditionOn = RecruitedIndex(),
        layout::Union{Nothing, ContactPairsLayout} = nothing
    )
    validate_infection_likelihood(model)
    return loglikelihood(
        data, model.process; condition_on, susceptibility = model.interventions, layout
    )
end
