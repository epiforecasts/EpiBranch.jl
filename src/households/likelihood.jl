# ── Household pairwise survival likelihood ───────────────────────────
#
# Household methods for EpiBranch's pairwise survival likelihood. The density,
# its compiled pair layout and the community hazard term work for any contact
# structure and live in EpiBranch. A household population supplies its partition
# as the contact structure: household-mates are each other's possible infectors.

# ── The household infection layer ────────────────────────────────────

"""
    HouseholdInfections(household_of, infection_time, infectious_time, removal_time, is_index;
                        community_end = Inf, followup_end = Inf, host_times = (;), seeded = nothing)

Household outbreak data for the pairwise likelihood: for each person, their
household, when they were infected, when their infectious period started and
ended, and whether they were an index case. Household members are each other's
possible infectors. `household_of` gives each person's household; the other
per-person vectors, `followup_end` and `host_times` are as described
for [`InfectionLayer`](@ref). `community_end` is the day community introductions
stop. For data cut at a date, set `followup_end` to that
date. `seeded`, a mask like `is_index`, marks chosen
initial cases, which the likelihood conditions on even when a community hazard
explains every other infection. Read one from a simulation with
[`household_infections`](@ref), or build it from data, imputing unobserved
infection times in inference.
"""
struct HouseholdInfections{
        T <: Real, H <: NamedTuple, VI <: AbstractVector,
        VT <: AbstractVector, VF <: AbstractVector, VR <: AbstractVector,
        VB <: AbstractVector, VS <: AbstractVector,
    } <: InfectionLayer
    household_of::VI
    infection_time::VT
    infectious_time::VF
    removal_time::VR
    is_index::VB
    community_end::T
    followup_end::T
    host_times::H
    seeded::VS
end

function HouseholdInfections(
        household_of, infection_time, infectious_time,
        removal_time, is_index; community_end = Inf, followup_end = Inf, host_times = (;),
        seeded = nothing
    )
    fields = infection_layer_fields(
        length(household_of), infection_time,
        infectious_time, removal_time, is_index; community_end, followup_end, host_times, seeded
    )
    return HouseholdInfections(collect(Int, household_of), fields...)
end

Base.length(d::HouseholdInfections) = length(d.household_of)

# Household-mates are each other's possible infectors.
contact_structure(d::HouseholdInfections) = d.household_of
seeded_hosts(d::HouseholdInfections) = d.seeded

"""
    household_infections(state, model::ModelSpec; community_end = _community_end(model.process),
                         followup_end = Inf, host_times = ()) -> HouseholdInfections

Collect who was infected when from a household outbreak simulated from
`model` (infection times, start and end of each infectious period, index
cases), in the form the pairwise likelihood needs. The infectious periods are
the ones the simulation used, as described for [`InfectionLayer`](@ref).
Besides the infectious periods, the event times listed below are recorded, and
`loglikelihood` applies interventions that change susceptibility, such as
vaccination, from them. Any other effect on transmission must be built into
the kernel passed to the likelihood. A bare `HouseholdProcess` is
accepted too (its infectious period starts at `:infection`, and it has no
interventions).

`host_times` names further per-person event times to record, such as
`(:onset_time,)`, read from each person's state (`missing` where a person has
none), for a [`PairKernel`](@ref) to use. The times the model's interventions
need (see [`susceptibility_host_times`](@ref)), such as a vaccinee's
`:immunity_time`, are recorded as well.
"""
function household_infections(
        state::SimulationState,
        model::ModelSpec{<:HouseholdProcess}; community_end = _community_end(model.process),
        followup_end = Inf, host_times = ()
    )
    _warn_uncovered_episodes(state)
    household_of = [ind.state[:household]::Int for ind in individuals(state)]
    columns = infection_layer_columns(state, model)
    return HouseholdInfections(
        household_of, columns...; community_end, followup_end,
        host_times = layer_host_times(state, model, host_times),
        seeded = seeded_column(state)
    )
end

# `infection_layer_columns` reads each individual's live fields. A
# progression reaching `:susceptible_again` moves those fields on to the
# person's latest infection once a household race lets `HostImmunity`
# reinfect them (see `_allows_reinfection` in EpiBranch's race_closing.jl): the
# earlier episode is archived onto `episodes` instead, and neither this
# layer nor `loglikelihood` reads it.
function _warn_uncovered_episodes(state::SimulationState)
    any(ind -> !isempty(ind.episodes), individuals(state)) || return nothing
    @warn "this outbreak has hosts with more than one infection episode " *
        "(`ind.episodes`), from a progression that reaches `:susceptible_again`; " *
        "`household_infections` records only each host's current episode, so " *
        "`loglikelihood` is the likelihood of that episode alone, not of the " *
        "full reinfection history."
    return nothing
end

function household_infections(
        state::SimulationState, process::HouseholdProcess;
        kwargs...
    )
    return household_infections(state, ModelSpec(process); kwargs...)
end

"""
    loglikelihood(data::HouseholdInfections, model::HouseholdProcess;
                  condition_on = RecruitedIndex(), susceptibility = nothing,
                  layout = nothing) -> Float64
    loglikelihood(data::HouseholdInfections, model::ModelSpec{<:HouseholdProcess};
                  condition_on = RecruitedIndex(), layout = nothing) -> Float64

Log-likelihood of household outbreak data under `model`'s contact interval and
community hazard, conditioning on index cases as `condition_on` says (see
[`compile_household_pairs`](@ref)). It is
`pairwise_surv_loglik(model.kernel, data, layout; external_hazard, susceptibility)`, with the rate of the
model's [`IntroductionHazard`](@ref) as `external_hazard`.
For a `ModelSpec`, `susceptibility` is the interventions of the model, so a
vaccination in the model is evaluated from the immunity times
[`household_infections`](@ref) recorded.

The pair layout is rebuilt on every call unless `layout` supplies one. In a
fitting loop, build it once with [`compile_household_pairs`](@ref) and pass it
as `layout`, together with the rate of the model's [`IntroductionHazard`](@ref); `condition_on` is then
ignored. A layout is fixed to the data it was built from. Rebuild it when the set of infected members
changes, and at every evaluation with `condition_on = EarliestInfected()`.
"""
function Distributions.loglikelihood(
        data::HouseholdInfections, model::HouseholdProcess;
        condition_on::ConditionOn = RecruitedIndex(), susceptibility = nothing,
        layout::Union{Nothing, ContactPairsLayout} = nothing
    )
    if layout === nothing
        layout = compile_household_pairs(
            data; external_hazard = _external_hazard(model), condition_on
        )
    end
    return pairwise_surv_loglik(
        model.kernel, data, layout; external_hazard = _external_hazard(model), susceptibility
    )
end

function Distributions.loglikelihood(
        data::HouseholdInfections,
        model::ModelSpec{<:HouseholdProcess};
        condition_on::ConditionOn = RecruitedIndex(),
        layout::Union{Nothing, ContactPairsLayout} = nothing
    )
    validate_infection_likelihood(model)
    return loglikelihood(
        data, model.process; condition_on, susceptibility = model.interventions, layout
    )
end

# ── Compiled pair layout ─────────────────────────────────────────────

"""
    HouseholdPairsLayout

The list of who could have infected whom in a household population, for the
pairwise likelihood: each row is one ordered (susceptible, household member)
pair. It is another name for EpiBranch's [`ContactPairsLayout`](@ref), built
from households. Build it with [`compile_household_pairs`](@ref).
"""
const HouseholdPairsLayout = ContactPairsLayout

"""
    compile_household_pairs(household_of, is_index, infected; external_hazard=0.0)
    compile_household_pairs(data::HouseholdInfections; external_hazard=0.0, condition_on=RecruitedIndex())

List once who could have infected whom in a household population, where
household members are each other's possible infectors; this is
[`compile_contact_pairs`](@ref) for households, with the arguments described
there. Evaluate the result with
`pairwise_surv_loglik(kernel, data, layout; external_hazard)`.

`condition_on` is a [`ConditionOn`](@ref) rule saying how to condition on the
index case: which member of each household the likelihood takes as given,
when the `external_hazard` does not explain index cases (when it does, every
infection is explained and the rule has no effect). [`RecruitedIndex`](@ref),
the default, conditions on the recruited index case, `data.is_index`, fixed
when the data are read. [`EarliestInfected`](@ref) conditions on the household
member with the earliest `infection_time` in `data`, worked out on every call.
Use it when the recruited index case need not be the first member infected,
which is expected in real recruited households; otherwise an imputed infection
time earlier than the recruited index case's makes the likelihood impossible
(`-Inf`). Because the conditioned member can change between calls, build a
fresh layout for `EarliestInfected` on every evaluation rather than reusing
one across imputed infection times.
"""
function compile_household_pairs(
        household_of::AbstractVector{<:Integer},
        is_index::AbstractVector{Bool},
        infected::AbstractVector{Bool};
        external_hazard = 0.0
    )
    return compile_contact_pairs(household_of, is_index, infected; external_hazard)
end

function compile_household_pairs(
        d::HouseholdInfections; external_hazard = 0.0,
        condition_on::ConditionOn = RecruitedIndex()
    )
    return compile_contact_pairs(d; external_hazard, condition_on)
end
