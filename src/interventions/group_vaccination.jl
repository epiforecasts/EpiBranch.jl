# ── GroupVaccination ─────────────────────────────────────────────────

"""
    GroupVaccination(; leaky_efficacy, infectiousness_efficacy = 0.0,
                     all_or_nothing_efficacy = 1, eligibility = OnLabConfirmation(),
                     coverage = 1.0, dose_delay = 0.0, group_key = :group,
                     disease_efficacy = (;), delay_to_immunity = 0.0,
                     leaky_waning = nothing, all_or_nothing_duration = Inf,
                     dose_label = :default, effect = nothing)

Vaccinate everyone in a case's group (a community, health area or household)
once a case there is confirmed or suspected: the usual fallback when no ring
of contacts can be traced. Every member is vaccinated, whether or not they
have any traced link to the case. Groups come from the [`groups`](@ref)
population characteristic (stored under `group_key`, default `:group`).

# Examples
```julia
# Vaccinate the whole community 2 days after a case there is lab-confirmed
GroupVaccination(leaky_efficacy = 0.7, eligibility = OnLabConfirmation(), dose_delay = 2.0)
```

# Arguments
- `eligibility`: which cases trigger vaccination of their group, using the
  same rules as [`ContactTracing`](@ref) but applied to the case:
  `OnLabConfirmation()` (default) once a case has tested positive,
  `OnSymptomOnset()` on suspicion alone, combined with `&`, `|` and `!`. The
  rule's [`trigger_time`](@ref EpiBranch.trigger_time) sets when the group
  counts as having a case.
- `dose_delay`: days from that trigger to vaccination, for example the time a
  vaccination team needs to reach the group. A number, a distribution or a
  function, drawn once per member, so members can be reached on different
  days. If the dose moves to an earlier trigger, `dose_delay` and
  `delay_to_immunity` are drawn again.
- `coverage`, `leaky_efficacy`, `infectiousness_efficacy`, `all_or_nothing_efficacy`,
  `disease_efficacy`, `delay_to_immunity`, `leaky_waning`, `all_or_nothing_duration`, `dose_label`,
  `effect`: as for [`RingVaccination`](@ref). Pairing `coverage`
  with [`vaccine_acceptance`](@ref) on the same `group_key` clusters refusal by
  group. `disease_efficacy` does not wane.

A group is vaccinated at the trigger time of its *earliest* eligible case;
later cases in the same group do not move the date. Members who appear later
(a case infected later in the same group) are vaccinated at that same date
plus `dose_delay`, so they are protected only from exposures after that, as
for members already present. Doses grow with group size, where
[`RingVaccination`](@ref) doses grow with ring size.

# Group vaccination as a fallback to ring vaccination

Listing a [`RingVaccination`](@ref) before a `GroupVaccination` with the
same `dose_label` makes the group dose a fallback: a member the ring has
already vaccinated is skipped, so the group dose reaches only those the ring
did not:

```julia
[ContactTracing(OnLabConfirmation(), 0.7, Exponential(1.0), Quarantine(duration = 7.0)),
 RingVaccination(leaky_efficacy = 0.9),
 GroupVaccination(leaky_efficacy = 0.6)]
```

Needs the group characteristic and whatever `eligibility` needs, such as the
test result from [`Isolation`](@ref) for the default `OnLabConfirmation()`.

Unlike [`RingVaccination`](@ref) and [`MassVaccination`](@ref), which act
only on new contacts as they are made, `GroupVaccination` also checks a case's
group once its own infection is settled, on every model: an index case, or
one whose own trigger (such as lab confirmation) only becomes true after it
last made a contact, is still reached.

In network and household models, the dose can also reach the settling case
itself and members not yet infected, subject to scheduling and capacity.
Cases there are settled in order of infection, not of eligibility, so a
member can turn out eligible earlier than the person who infected them. A
member whose infection is not yet settled has their dose moved earlier if an
earlier trigger is found later; a member already settled keeps their dose
date, as does a dose another vaccination already gave.

For a campaign with repeat visits, `coverage` is the final probability of being
reached, and `dose_delay` can describe the first successful visit. A person
not covered is not marked as having refused: record willingness as a
population characteristic when that distinction matters. See
[Repeat campaign visits](@ref) for an example using these inputs.
"""
struct GroupVaccination{V <: AbstractVaccineEffect, E <: TraceEligibility, C, DD} <:
    AbstractVaccination
    effect::V
    eligibility::E
    coverage::C
    dose_delay::DD
    group_key::Symbol
end

function GroupVaccination(;
        eligibility = OnLabConfirmation(), coverage = 1.0,
        dose_delay = 0.0, group_key = :group, effect = nothing, keywords...
    )
    _check_effect_keywords(
        GroupVaccination,
        (:eligibility, :coverage, :dose_delay, :group_key), keywords
    )
    return GroupVaccination(
        _effect_from(GroupVaccination, effect, keywords), eligibility, coverage,
        dose_delay, group_key
    )
end

vaccine_effect(gv::GroupVaccination) = getfield(gv, :effect)

function required_fields(gv::GroupVaccination)
    return union([gv.group_key], required_fields(gv.eligibility))
end

# A group's members under `key`, from an index this intervention keeps in the
# run's `scratch` and grows incrementally as `state.individuals` grows: only
# the tail added since the last query is scanned, rather than every individual
# on every call. Correct because membership is set once, at creation, and never
# changes afterwards (see `groups`/`group_attribute`), so an id already indexed
# never needs revisiting. On a lazily populated model (see
# `EpiBranch.lazily_populate!`), `state.individuals` is already at its full
# length from the start, so the first call realises everyone not yet created:
# knowing who belongs to a group needs the whole population, the same as
# `acts_on_population` does.
function _group_members(state::SimulationState, key::Symbol, group)
    seen, index = get!(state.scratch, (:group_members, key)) do
        (Ref(0), Dict{Any, Vector{Int}}())
    end::Tuple{Base.RefValue{Int}, Dict{Any, Vector{Int}}}
    n = length(individuals(state))
    for id in (seen[] + 1):n
        g = get(_realised!(state, id).state, key, nothing)
        g === nothing && continue
        push!(get!(index, g, Int[]), id)
    end
    seen[] = n
    return get(index, group, Int[])
end

# What `GroupVaccination` remembers of each group between calls, kept in the
# run's `scratch` so that a call costs time in the members not yet dealt with
# and not in the size of the group. It holds the trigger time of the group so
# far and a queue of the members still to be offered a dose at that trigger.
# Only a case settling can bring a trigger forward, so each call folds in just
# the members it is handed. A member leaves the queue once it has nothing left
# to be offered. A trigger that moves earlier puts the whole group back in the
# queue, because a dose already given may then move (see `may_revise`).
mutable struct _GroupOffers
    gv::Any
    trigger::Dict{Any, Float64}
    queue::Dict{Any, Vector{Int}}
    seen::Dict{Any, Int}
end

# The intervention is model data, so a copied run keeps the same object. The
# record is matched to its intervention by identity, and a deep-copied one
# holding a vector (a `DiscreteNonParametric` delay, say) is not identical to
# the model's, which would drop every group's trigger and queue.
function Base.deepcopy_internal(rec::_GroupOffers, seen::IdDict)
    haskey(seen, rec) && return seen[rec]::_GroupOffers
    copied = _GroupOffers(
        rec.gv, Base.deepcopy_internal(rec.trigger, seen),
        Base.deepcopy_internal(rec.queue, seen), Base.deepcopy_internal(rec.seen, seen)
    )
    seen[rec] = copied
    return copied
end

function _group_offers(gv::GroupVaccination, state)
    key = (:group_offers, gv.group_key, dose_label(gv))
    rec = get(state.scratch, key, nothing)
    if rec === nothing || !(rec.gv === gv)
        rec = _GroupOffers(
            gv, Dict{Any, Float64}(), Dict{Any, Vector{Int}}(), Dict{Any, Int}()
        )
        state.scratch[key] = rec
    end
    return rec::_GroupOffers
end

# Fold `m`, a member of `group`, into the group's trigger time: the earliest
# time any of its cases meets `eligibility`, tested against the case itself in
# both the infector and contact slots because the policy describes a property of
# a case, not a pair. A trigger that moves earlier puts every member of the
# group back in the queue.
function _note_trigger!(rec::_GroupOffers, gv::GroupVaccination, state, m, group)
    is_infected(m) || return nothing
    is_eligible(gv.eligibility, m, m, state) || return nothing
    tt = trigger_time(gv.eligibility, m, state)
    isnan(tt) && return nothing
    tt < get(rec.trigger, group, Inf) || return nothing
    rec.trigger[group] = tt
    empty!(get!(rec.queue, group, Int[]))
    rec.seen[group] = 0
    return nothing
end

# The queue of the group, with any members gained since the last call added.
function _queued_members(rec::_GroupOffers, gv::GroupVaccination, state, group)
    ids = _group_members(state, gv.group_key, group)
    queue = get!(rec.queue, group, Int[])
    seen = get(rec.seen, group, 0)
    for i in (seen + 1):length(ids)
        push!(queue, ids[i])
    end
    rec.seen[group] = length(ids)
    return queue
end
