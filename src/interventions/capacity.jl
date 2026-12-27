# What `CapacityConstrained` and `HeldCapacity` share: both ration an
# intervention's `capacity_key` resource, leave its other hooks to it, and
# differ only in how the resource is counted (`_ration_own_effect!`).
abstract type _CapacityWrapper <: InterventionWrapper end

"""
    RefusalPolicy

The treatment by a capacity wrapper ([`CapacityConstrained`](@ref),
[`HeldCapacity`](@ref)) of an action its resource turns away. A new
policy is a subtype with a method of
[`refused_action`](@ref EpiBranch.refused_action), with no change to either
wrapper.
"""
abstract type RefusalPolicy end

"""
    DropRefused()

The default [`RefusalPolicy`](@ref): an action that does not fit is discarded.
It uses no capacity and is not queued; the person may be offered the action
again if reached again later.
"""
struct DropRefused <: RefusalPolicy end

"""
    DeferRefused(; max_periods = 100)

A [`RefusalPolicy`](@ref) that moves an action that does not fit to the
earliest later date that does, so the person is served late rather than not at
all. The action keeps its effect and takes the new date, and that date counts
against the resource from then on.

Under [`CapacityConstrained`](@ref) that date is the start of the first later
period with room, and `max_periods` is how many periods ahead are tried before
the action is dropped after all (a budget of zero never has room). Under
[`HeldCapacity`](@ref) it is the first moment a stay ends and frees a place
(`max_periods` is not used).
"""
struct DeferRefused <: RefusalPolicy
    max_periods::Int
    function DeferRefused(max_periods::Integer)
        max_periods > 0 || throw(
            ArgumentError("max_periods must be positive, got $max_periods")
        )
        return new(max_periods)
    end
end
DeferRefused(; max_periods::Integer = 100) = DeferRefused(max_periods)

"""
    refused_action(policy, wrapper, usage, action) -> Union{InterventionAction, Nothing}

For extension authors: the [`InterventionAction`](@ref) to admit in place of
`action`, which the resource of `wrapper` has just turned away, or `nothing` to
drop it. `usage` is the record the resource keeps for the people drawing on the
same budget as `action.individual`. A policy defines a method for each wrapper
it supports; [`DropRefused`](@ref) and [`DeferRefused`](@ref) are the
built-in ones.
"""
refused_action(::DropRefused, wrapper, usage, action) = nothing

# A policy that cannot work with a given wrapper setting says so when the
# wrapper is built rather than when a run first refuses someone.
_check_refusal_policy(::RefusalPolicy, intervention) = nothing
function _check_refusal_policy(::DeferRefused, intervention)
    resolves_under_capacity(intervention) && throw(
        ArgumentError(
            "DeferRefused needs an intervention that proposes actions; " *
                "$(typeof(intervention)) sets its effect directly, so a refused " *
                "one can only be dropped"
        )
    )
    return nothing
end

"""
    UnusedBudget

The policy of [`CapacityConstrained`](@ref) for capacity a period leaves unused:
[`CarryOver`](@ref) or [`ExpireUnused`](@ref).
"""
abstract type UnusedBudget end

"""
    CarryOver()

The default [`UnusedBudget`](@ref): unused capacity is added to later periods.
"""
struct CarryOver <: UnusedBudget end

"""
    ExpireUnused()

An [`UnusedBudget`](@ref) that loses unused capacity: each period has only its
own allowance.
"""
struct ExpireUnused <: UnusedBudget end

"""
    CapacityConstrained(intervention; budget_per_period, period=Inf,
                        unused_budget=CarryOver(), priority=default_capacity_priority,
                        on_refusal=DropRefused())

Limit the reach of an intervention, such as a fixed number of
vaccine doses per day: `budget_per_period` people every `period` days.

# Examples
```julia
# Ring vaccination with 5 doses a day
CapacityConstrained(RingVaccination(leaky_efficacy = 0.8); budget_per_period = 5.0, period = 1.0)

# Group vaccination with 200 doses in total
CapacityConstrained(GroupVaccination(leaky_efficacy = 0.8); budget_per_period = 200.0)

# Group vaccination with a daily number of doses that changes over the campaign
doses = Steps([10.0, 17.0], [0.0, 500.0, 0.0])
CapacityConstrained(GroupVaccination(leaky_efficacy = 0.9); budget_per_period = doses, period = 1.0)
```

# Arguments
- `budget_per_period`: number of people that can be served per period, a fixed
  number or a calendar schedule ([`Steps`](@ref), [`Seasonal`](@ref), or a
  callable `t -> budget(t)`) giving a different number for the period
  starting on each calendar day `t`. A finite `period` is required with a
  schedule to determine the period start at which
  to read the budget. A [`PerGroup`](@ref) gives each group of the
  population of the model, or of an attribute of the people, its own number or
  schedule instead of one pool for everyone.
- `period`: length of a period in days, measured on the date each dose is
  actually given. `Inf` (default) gives a single budget for the whole
  outbreak.
- `unused_budget`: the policy for capacity a period leaves unused, an
  [`UnusedBudget`](@ref). [`CarryOver`](@ref) (default) adds it to later
  periods; [`ExpireUnused`](@ref) gives each period its own allowance. With a
  schedule, a later period's own allowance is still read off the schedule
  at its own start, not at the point a run has reached.
- `priority`: function `(individual, state) -> number` ordering who is served
  first, lowest first, with ties kept in order. The default,
  [`default_capacity_priority`](@ref), serves traced contacts in the order
  they were traced.
- `on_refusal`: what happens to an action the budget turns away, a
  [`RefusalPolicy`](@ref). [`DropRefused`](@ref) (default) discards it;
  [`DeferRefused`](@ref) books it into the first later period with room.
  Deferral needs a finite `period` and an intervention that proposes actions.

Each case's actions are offered together, in the order the simulation settles
cases, and each is checked against the budget of the period its own proposed
date falls in, whatever day the case itself was settled on. Under the default
policy, people turned away use no capacity and are not queued, though they may
be offered the intervention again if reached again later; with
[`DeferRefused`](@ref) they are instead given a later date, which then counts
against the budget of that period. Only whole people are served, so a
fraction of remaining capacity serves nobody. Interventions with the same dose
label share one budget, and doses given by another intervention under that
label count against it; use different labels for separate budgets.
[`capacity_usage`](@ref) reports the capacity used and available.

By default all groups share one budget, in every model. A [`PerGroup`](@ref)
`budget_per_period` splits it: each group (a district, a treatment centre), of
the population of the model or named by an attribute of the people, gets its own budget with the same `period`,
`unused_budget` and `priority`, tracked separately from the others. Pass the group
name to `capacity_usage` to read the usage of one group.

[`Scheduled`](@ref) and `CapacityConstrained` can be combined in either
order: both check each action's own proposed date.

!!! note "Supported models"
    In network, household and mass-action models, ring, group and mass
    vaccination can all be capacity-limited, with any `eligibility_window`: a
    dose a network or household race withdraws for falling outside the window (see
    [`RingVaccination`](@ref)) counts against no capacity from then on, and
    the budget it used becomes available to the next candidate.

    [`ContactTracing`](@ref) and [`SourceTracing`](@ref) can be capacity-limited
    too, when the `action` is a [`Quarantine`](@ref): a contact is still found and still grows a ring
    once budget runs out, but is not itself quarantined until a place frees
    up. `FlagOnly` and `RecordOnly` have no removal to ration. [`Isolation`](@ref) can also be
    capacity-limited, as a count of isolations admitted per period rather than
    beds held at once: a case turned away is not isolated, or with
    [`DeferRefused`](@ref) is isolated in the first later period with room.
    For a cap on how many are isolated at once, see [`HeldCapacity`](@ref).

For extension authors: a new intervention can be capacity-limited by defining
[`intervention_actions`](@ref EpiBranch.intervention_actions) and
[`capacity_key`](@ref EpiBranch.capacity_key). Group vaccination offers every
eligible member of a triggered group as a separate person to serve. One that
instead sets its effect directly in
[`resolve_individual!`](@ref EpiBranch.resolve_individual!), and declares
[`resolves_under_capacity`](@ref EpiBranch.resolves_under_capacity), defines [`intervention_time`](@ref EpiBranch.intervention_time),
[`reset!`](@ref EpiBranch.reset!) and `capacity_key` instead:
`CapacityConstrained` then undoes the effect once the budget is spent, the
way `Scheduled` already undoes one outside its own window.
"""
struct CapacityConstrained{I <: AbstractIntervention, F, B} <: _CapacityWrapper
    intervention::I
    budget_per_period::B
    period::Float64
    unused_budget::UnusedBudget
    priority::F
    on_refusal::RefusalPolicy
end

_carries_over(cc::CapacityConstrained) = cc.unused_budget isa CarryOver

# The budget per period is counted on the clock of the population.
gates_on_population_clock(::CapacityConstrained) = true

function CapacityConstrained(
        intervention::AbstractIntervention;
        budget_per_period, period::Real = Inf, unused_budget::UnusedBudget = CarryOver(),
        priority = default_capacity_priority, on_refusal::RefusalPolicy = DropRefused()
    )
    budget = _prepared_budget(budget_per_period)
    period > 0 || throw(ArgumentError("period must be positive, got $period"))
    isfinite(period) || !_has_schedule(budget) || throw(
        ArgumentError("budget_per_period as a schedule needs a finite period")
    )
    _check_refusal_policy(on_refusal, intervention)
    on_refusal isa DeferRefused && !isfinite(period) && throw(
        ArgumentError("DeferRefused needs a finite period to defer into")
    )
    return CapacityConstrained(
        intervention, budget, Float64(period), unused_budget, priority, on_refusal
    )
end

# A fixed budget is validated and floated; a calendar schedule
# validates itself when it is built (`Steps`'s own values, say), so nothing
# further is checked here.
function _prepared_budget(budget::Real)
    budget >= 0 || throw(
        ArgumentError("budget_per_period must be non-negative, got $budget")
    )
    return Float64(budget)
end
_prepared_budget(pg::PerGroup) =
    PerGroup(pg.groups, Any[_prepared_budget(b) for b in pg.budgets], pg.group_key)
_prepared_budget(schedule) = schedule

"""
    default_capacity_priority(individual, state) -> Float64

Default order in which [`CapacityConstrained`](@ref) serves people: first
come, first served by the day they were traced. Someone who was not traced
comes last, after everyone traced at the same point of the simulation.
"""
function default_capacity_priority(individual, state)
    t = _state_real(individual.state, :trace_time, NaN)
    return isnan(t) ? Inf : t
end

"""
    capacity_key(intervention) -> Symbol

For extension authors: the key in `ind.state` that marks a person as having
used one unit of `intervention`'s capacity (for vaccination, received the dose
with its `dose_label`). [`CapacityConstrained`](@ref) counts it to measure how
much capacity has been used. Defined for [`RingVaccination`](@ref),
[`MassVaccination`](@ref) and [`GroupVaccination`](@ref). Define it, and
[`capacity_time_key`](@ref EpiBranch.capacity_time_key), to make a new
intervention capacity-limited.
"""
function capacity_key(iv::AbstractIntervention)
    throw(
        ArgumentError(
            "CapacityConstrained needs a `capacity_key` method for $(typeof(iv)) " *
                "to know which state key measures how much of its resource has been " *
                "used. See the Extending guide."
        )
    )
end

"""
    capacity_time_key(intervention) -> Symbol

For extension authors: the key in `ind.state` holding the day the
[`capacity_key`](@ref EpiBranch.capacity_key) was set (for vaccination, the
vaccination day). [`CapacityConstrained`](@ref) places usage, including a
dose given by another intervention sharing the same capacity, in the period
this date falls in, so a dose a delay dates later than its admission is
charged to the day it is actually given.
"""
function capacity_time_key(iv::AbstractIntervention)
    throw(
        ArgumentError(
            "CapacityConstrained needs a `capacity_time_key` method for " *
                "$(typeof(iv)) to measure usage within a period. " *
                "See the Extending guide."
        )
    )
end

# Which of a wrapper's budgets `individual` draws on: `nothing` for one pool
# shared by everyone, or, for a `PerGroup` budget, the group of the person in
# the population of the model. It dispatches on `individual` rather than a
# proposed action, so the same value is found again for someone already served
# in an earlier call, from their recorded state alone.
_resource_of(::AbstractIntervention, individual, state) = nothing

_resource_of(w::InterventionWrapper, individual, state) =
    _resource_of(wrapped_intervention(w), individual, state)

_resource_budget(cc::CapacityConstrained) = cc.budget_per_period
_resource_budget(hc) = hc.capacity

_resource_of(w::_CapacityWrapper, individual, state) =
    _split_resource(_resource_budget(w), individual, state)
_split_resource(budget, individual, state) = nothing
_split_resource(pg::PerGroup, individual, state) = _group_of(pg, state, individual)

# The group of `individual`: its `group_key` attribute, or for `:type` its
# group in the population of `state`.
function _group_of(pg::PerGroup, state, individual)
    pg.group_key === :type && return _population_group_of(state, individual)
    group = get(individual.state, pg.group_key, nothing)
    group === nothing && throw(
        ArgumentError(
            "PerGroup reads the group of each person from `:$(pg.group_key)`, " *
                "which person $(individual.id) does not have"
        )
    )
    return _group_name(group)
end

function _population_group_of(state, individual)
    names = _group_names(state.population)
    keys = get(state.scratch, :_mixing_by, ())
    isempty(keys) && return names[individual_type(individual)]
    return _group_name(Tuple(individual.state[k] for k in keys))
end

# `cc` with the budget of the resource a person draws on: `cc` itself for one
# pool shared by everyone.
_for_resource(cc::CapacityConstrained, resource) =
    _for_resource(cc.budget_per_period, cc, resource)
_for_resource(::Any, cc::CapacityConstrained, resource) = cc
function _for_resource(pg::PerGroup, cc::CapacityConstrained, resource)
    budget = _budget_of(pg, resource)
    return CapacityConstrained(
        cc.intervention, budget, cc.period, cc.unused_budget, cc.priority, cc.on_refusal
    )
end

# The resource a user names in `capacity_usage` and `held_usage`: the name of
# a group when the budget is per group.
_user_resource(::Any, key) = key
_user_resource(::PerGroup, key) = _group_name(key)

# The `PerGroup` budgets among `interventions`, looking through wrappers.
_per_group_budgets(::Nothing) = PerGroup[]
_per_group_budgets(ivs) = reduce(vcat, (_per_group_budgets(iv) for iv in ivs); init = PerGroup[])
function _per_group_budgets(w::_CapacityWrapper)
    own = _resource_budget(w) isa PerGroup ? [_resource_budget(w)] : PerGroup[]
    return vcat(own, _per_group_budgets(w.intervention))
end
_per_group_budgets(w::InterventionWrapper) = _per_group_budgets(wrapped_intervention(w))
_per_group_budgets(::AbstractIntervention) = PerGroup[]

# Fails before a run starts when a budget per group does not fit the
# population of the model.
function _check_group_budgets(interventions, population)
    for pg in _per_group_budgets(interventions)
        _group_budgets(pg, population)
    end
    return nothing
end

# Any vaccination counts against a budget under its dose label, as
# `record_dose!` promises.
capacity_key(v::AbstractVaccination) = _vaccinated_key(dose_label(v))
capacity_time_key(v::AbstractVaccination) = _vaccination_time_key(dose_label(v))

# `Isolation` sets its own effect directly in `resolve_individual!` rather
# than proposing an action; `:_isolation_handle` is the handle it already
# keeps to tell its own isolation from a quarantine layered under it (see its
# `reset!`), present exactly when "this budget was spent on this person".
capacity_key(::Isolation) = :_isolation_handle
capacity_time_key(::Isolation) = :_isolation_start

# The resource key of a tracer depends on its action: a `Quarantine` has a
# removal to ration, `FlagOnly` does not.
function capacity_key(ct::_Tracing)
    key = capacity_key(ct.action)
    key === nothing && throw(
        ArgumentError(
            "CapacityConstrained needs a `capacity_key` method for $(typeof(ct.action)) " *
                "to know which state key measures how much of `ContactTracing`'s " *
                "follow-up capacity a person has used. See the Extending guide."
        )
    )
    return key
end
function capacity_time_key(ct::_Tracing)
    key = capacity_time_key(ct.action)
    key === nothing && throw(
        ArgumentError(
            "CapacityConstrained needs a `capacity_time_key` method for " *
                "$(typeof(ct.action)) to measure usage within a period. See the " *
                "Extending guide."
        )
    )
    return key
end
# An action with no resource to ration, such as `FlagOnly`, answers
# `nothing`; the tracer above turns that into the error a wrapper needs, and
# a tracer applying the action can tell by dispatch alone, without reflection
# on every trace, whether there is a use to file.
capacity_key(::TraceAction) = nothing
capacity_time_key(::TraceAction) = nothing
# `:_quarantine_removal_handles` is the list of handles `apply_trace!` keeps
# for the entries it has recorded (see `_reset_traced!`),
# present and non-empty exactly when a quarantine has used the budget.
capacity_key(::Quarantine) = :_quarantine_removal_handles
capacity_time_key(::Quarantine) = _QUARANTINE_START_KEY

# Whether an action for someone who has already used the resource still goes
# to the wrapped intervention. A dose does no harm there, because `record_dose!`
# skips a second one. A further trace of a quarantined contact would record a
# second entry with no budget or place charged for it. It is dropped.
_repeat_use_passes(::AbstractIntervention) = true
_repeat_use_passes(ct::_Tracing) = _repeat_use_passes(ct.action)
_repeat_use_passes(::TraceAction) = true
_repeat_use_passes(::Quarantine) = false
_repeat_use_passes(::Isolation) = false
_repeat_use_passes(w::InterventionWrapper) = _repeat_use_passes(wrapped_intervention(w))

function refused_action(p::DeferRefused, cc::CapacityConstrained, times, action)
    period_start, _ = _period_bounds(cc, action.time)
    for k in 1:p.max_periods
        t = period_start + k * cc.period
        _fits_budget(cc, times, Float64[], t) || continue
        return InterventionAction(action.individual, t, action.effect!, action.claim!)
    end
    return nothing
end

# The days a dose is refused for after `at` is refused: the whole period, as
# a period's budget does not depend on the day in it, and every period after it
# that the doses dated so far fill. Past the last dose every period has room
# unless the budget itself is nothing, so the search ends there, short of the
# truth rather than beyond it.
function _refused_span(cc::CapacityConstrained, own, times, at)
    isinf(cc.period) && return (-Inf, Inf)
    from, start = _period_bounds(cc, at)
    last_use = isempty(times) ? at : max(at, times[end])
    while start <= last_use
        _fits_budget(own, times, Float64[], start) && break
        start += cc.period
    end
    return (from, start)
end

# The start and end of the period containing `at`, in the scope `unused_budget`
# implies: `(0.0, Inf)`, a single period for the whole outbreak, when `period`
# is infinite.
function _period_bounds(cc::CapacityConstrained, at)
    isinf(cc.period) && return (0.0, Inf)
    period_start = floor(at / cc.period) * cc.period
    return (period_start, period_start + cc.period)
end

# Whether `value`, as held under a `capacity_key`, marks its budget spent: a
# vaccination's own key is a plain `Bool`; `Isolation`'s and `Quarantine`'s
# are the handle, or list of handles, of the removal entry (entries) they
# wrote, present exactly when the budget was used, however many there are.
_capacity_used(value::Bool) = value
_capacity_used(::Nothing) = false
_capacity_used(value::AbstractVector) = !isempty(value)
_capacity_used(value) = true

# Everyone who holds `iv`'s `capacity_key`, as `(individual, resource, time)`
# in population order: the resource they draw on and the date their use is
# counted against.
function _capacity_uses(iv, state)
    key = capacity_key(iv)
    time_key = capacity_time_key(iv)
    return (
        (ind, _resource_of(iv, ind, state), get(ind.state, time_key, -Inf))
            for ind in individuals(state) if _capacity_used(get(ind.state, key, nothing))
    )
end

# The time each already-given dose counts against, sorted and grouped by
# resource: the dose's own recorded date, so a dose a delay dates later
# than its admission is charged to the day it is actually given rather than to
# whichever call admitted it. Built once per call, in a single pass over the
# population regardless of how many distinct keys are in play, so the
# admission loop below can test each candidate's own date against cumulative
# usage without rescanning the population once per candidate or once per key.
function _dose_times_by_key(cc::CapacityConstrained, state)
    times = Dict{Any, Vector{Float64}}()
    for (_, resource, t) in _capacity_uses(cc, state)
        push!(get!(Vector{Float64}, times, resource), t)
    end
    _add_ledger_doses!(times, state, cc)
    foreach(sort!, values(times))
    return times
end

# The sorted dose times for one resource, `nothing` for one budget shared by
# every recipient.
function _dose_times(cc::CapacityConstrained, state, key = nothing)
    return get(_dose_times_by_key(cc, state), key, Float64[])
end

# `admit_actions!`'s record of who has already drawn on each capacity key's
# resources, kept in `state.scratch`. It is keyed on
# `capacity_key(cc.intervention)` rather than on `cc`, which lets wrappers
# sharing a dose label see the admissions of each other. Seeded by one
# population scan, then grown as each dose is admitted; `scanned` is how far
# along `state.individuals` the scan has reached, which lets people created
# since be picked up without rescanning everyone. `recorded` remembers which
# resource and date the use of each person was filed under, so that a dose
# withdrawn outside the admission path of this cache can be taken back out.
# Doses recorded by paths with no wrapper (an unwrapped vaccination sharing the
# label, a direct `record_dose!`) count too: `record_dose!` files them through
# `_note_capacity_use!` whenever a cache for its label exists, as the tracers do
# for a trace action. `intervention` is the one the cache was first built for,
# and every use is filed under its resource and `capacity_time_key`.
# `capacity_usage` and `_reset_unless_within_budget!` use the plain scan above,
# because they are called far less often than an action is admitted.
mutable struct _CapacityCache
    intervention::AbstractIntervention
    times::Dict{Any, Vector{Float64}}
    recorded::Dict{Int, Tuple{Any, Float64}}
    scanned::Int
end
_CapacityCache(iv) = _CapacityCache(iv, Dict{Any, Vector{Float64}}(), Dict{Int, Tuple{Any, Float64}}(), 0)

function _capacity_cache(cc::CapacityConstrained, state)
    cache = get!(
        () -> _CapacityCache(cc), state.scratch,
        (:capacity_cache, capacity_key(cc.intervention))
    )::_CapacityCache
    key = capacity_key(cc.intervention)
    n = length(individuals(state))
    if cache.scanned == 0
        for (ind, resource, t) in _capacity_uses(cc, state)
            push!(get!(Vector{Float64}, cache.times, resource), t)
            cache.recorded[ind.id] = (resource, t)
        end
        # A single sort per resource key here, rather than this scan calling
        # `_record_capacity_use!`'s one-at-a-time sorted insert, so seeding a
        # resource with many uses already recorded before this cache ever ran
        # costs one sort each, not one insertion's own shift per use.
        foreach(sort!, values(cache.times))
    else
        # Ids are positional in `state.individuals` (as `_drop_withdrawn!`
        # relies on too), so the people appended since the last call are
        # exactly those past the watermark; few arrive between admissions.
        for i in (cache.scanned + 1):n
            ind = individuals(state)[i]
            _capacity_used(get(ind.state, key, nothing)) && _record_capacity_use!(cache, ind, state)
        end
    end
    cache.scanned = n
    _drop_withdrawn!(cache, state)
    return cache
end

# File `ind`'s use under `key` in the running count, if one exists yet; if
# none does, the scan that seeds it will see the flag. Called where a dose is
# written, so that a dose given outside any wrapper's own admission counts
# as the docstring promises. The `scratch` check is for the minimal state
# `record_dose!` accepts outside a run.
function _note_capacity_use!(state, key, ind)
    hasproperty(state, :scratch) || return nothing
    cache = get(state.scratch, (:capacity_cache, key), nothing)
    cache === nothing && return nothing
    _record_capacity_use!(cache::_CapacityCache, ind, state)
    return nothing
end

"""
    record_capacity_use!(intervention, person, state)

For extension authors: tell any [`CapacityConstrained`](@ref) sharing
`intervention`'s resource that `person` has just used it, after setting its
[`capacity_key`](@ref EpiBranch.capacity_key) outside an action admitted
through the wrapper, as a tracer of your own does when it applies a
[`TraceAction`](@ref) directly. An action admitted through the wrapper, a
dose recorded by `record_dose!` and a trace applied by the built-in
tracers are all counted without it. `intervention` is a `TraceAction` or an
intervention with a `capacity_key` of its own; the call does nothing when no
wrapper shares that resource, or when a `TraceAction` has none to ration.
"""
function record_capacity_use!(intervention, person, state)
    key = capacity_key(intervention)
    key === nothing && return nothing
    _note_capacity_use!(state, key, person)
    return nothing
end

# File `ind`'s own use in `cache`, at the sorted position its date belongs:
# cases settle in infection order, so a dose dated earlier is often admitted
# after later ones (see `_fits_budget`), and `times` must stay searchable by
# date regardless of the order doses are recorded in. Someone already in
# `cache.recorded`, whether from the population scan that seeded it or from
# an earlier call, is counted once: left alone when their date and resource
# are unchanged, and moved when either has changed, as a dose revised to an
# earlier trigger (see `may_revise`) moves its date.
function _record_capacity_use!(
        cache::_CapacityCache, ind, state,
        times = get!(Vector{Float64}, cache.times, _resource_of(cache.intervention, ind, state))
    )
    resource = _resource_of(cache.intervention, ind, state)
    t = get(ind.state, capacity_time_key(cache.intervention), -Inf)
    if haskey(cache.recorded, ind.id)
        old_resource, old_t = cache.recorded[ind.id]
        old_resource == resource && old_t == t && return times
        old_times = cache.times[old_resource]
        deleteat!(old_times, searchsortedfirst(old_times, old_t))
    end
    cache.recorded[ind.id] = (resource, t)
    insert!(times, searchsortedfirst(times, t), t)
    return times
end

# Take back out anyone `cache` counted whose own flag has since been unset
# directly on `state`, without going through this cache's own admission
# path: the budget they used becomes available again, exactly as a fresh
# scan would show. Costs the number of uses this cache has ever recorded,
# not the size of the population, so it stays worth paying on every call.
function _drop_withdrawn!(cache::_CapacityCache, state)
    isempty(cache.recorded) && return nothing
    key = capacity_key(cache.intervention)
    for id in collect(keys(cache.recorded))
        _capacity_used(get(individuals(state)[id].state, key, nothing)) && continue
        resource, t = pop!(cache.recorded, id)
        times = cache.times[resource]
        deleteat!(times, searchsortedfirst(times, t))
    end
    return nothing
end

# How many of the sorted `times`, together with `extra` (doses admitted so far
# within the current call, not yet visible to a fresh scan of `state`), fall
# strictly before `before`.
function _count_before(times::Vector{Float64}, extra::Vector{Float64}, before::Float64)
    return searchsortedfirst(times, before) - 1 + count(<(before), extra)
end

# The budget in force for the period starting on calendar day `t`: a fixed
# number unchanged by the day, or a schedule's own value there, read through
# the same calendar interface `Steps` and `Seasonal` give a `PairKernel`.
_period_budget(budget::Real, t) = budget
_period_budget(schedule, t) = calendar_multiplier(schedule, t)

# The total budget available across every period from the first up to, but
# excluding, the one ending at `period_end`: a fixed number times the number
# of periods begun, or, for a schedule, each period's own number
# summed, because a later period cannot be assumed to repeat an earlier one's.
_cumulative_budget(cc::CapacityConstrained, period_end, cum = nothing) =
    _cumulative_budget(cc.budget_per_period, cc.period, period_end, cum)
_cumulative_budget(budget::Real, period, period_end, cum) = (period_end / period) * budget
function _cumulative_budget(schedule, period, period_end, cum)
    n = round(Int, period_end / period)
    cum !== nothing && 0 < n <= length(cum) && return cum[n]
    return sum((_period_budget(schedule, k * period) for k in 0:(n - 1)); init = 0.0)
end

# Running totals of the schedule for the periods up to the one ending at
# `last_end`. One `_fits_budget` call makes many admission checks, and each
# reads its total from this table instead of re-summing the schedule.
function _cumulative_table(cc::CapacityConstrained, last_end)
    (cc.budget_per_period isa Real || isinf(cc.period)) && return nothing
    n = round(Int, last_end / cc.period)
    return cumsum([_period_budget(cc.budget_per_period, k * cc.period) for k in 0:(n - 1)])
end

# Doses used and available for the period containing `at`, in the scope
# `unused_budget` implies. Reused by the admission decision, once per candidate
# with its own proposed date, and by `capacity_usage`, with the simulation's
# current clock.
_usage_at(cc::CapacityConstrained, times, extra, at, cum = nothing) =
    _usage_at(cc.unused_budget, cc, times, extra, at, cum)

function _usage_at(::CarryOver, cc::CapacityConstrained, times, extra, at, cum)
    period_start, period_end = _period_bounds(cc, at)
    available = isinf(cc.period) ? _period_budget(cc.budget_per_period, period_start) :
        _cumulative_budget(cc, period_end, cum)
    return (used = _count_before(times, extra, period_end), available = available)
end

function _usage_at(::ExpireUnused, cc::CapacityConstrained, times, extra, at, cum)
    period_start, period_end = _period_bounds(cc, at)
    used = _count_before(times, extra, period_end) -
        _count_before(times, extra, period_start)
    return (used = used, available = _period_budget(cc.budget_per_period, period_start))
end

# Whether one more dose at `at` keeps every period within its allowance. With
# `CarryOver` a dose also counts against every later period, and the race
# admits doses in the order cases settle rather than by date, so a period
# that later doses already fill must still have room for this one.
function _fits_budget(cc::CapacityConstrained, times, extra, at)
    usage = _usage_at(cc, times, extra, at)
    usage.used + 1 <= usage.available || return false
    (_carries_over(cc) && isfinite(cc.period)) || return true
    _, own_end = _period_bounds(cc, at)
    last_t = max(at, isempty(times) ? at : times[end], isempty(extra) ? at : maximum(extra))
    cum = _cumulative_table(cc, _period_bounds(cc, last_t)[2])
    for later in (@view(times[searchsortedfirst(times, own_end):end]), extra)
        for t in later
            t >= own_end || continue
            u = _usage_at(cc, times, extra, t, cum)
            u.used + 1 <= u.available || return false
        end
    end
    return true
end

function _capacity_usage(cc::CapacityConstrained, state, at, key)
    resource = _user_resource(cc.budget_per_period, key)
    return _usage_at(_for_resource(cc, resource), _dose_times(cc, state, resource), Float64[], at)
end

# The indices of `individuals` sharing each resource, as a vector of groups in
# the order their key is first seen, so processing one group ahead of another
# never depends on the order a `Dict`'s own hashing would iterate them in. A
# budget shared by everyone puts everyone in a single group, `nothing`.
function _resource_groups(cc, state, individuals)
    order = Any[]
    groups = Dict{Any, Vector{Int}}()
    for (i, ind) in enumerate(individuals)
        key = _resource_of(cc, ind, state)
        haskey(groups, key) || push!(order, key)
        push!(get!(Vector{Int}, groups, key), i)
    end
    return [groups[key] for key in order], order
end

# `CapacityConstrained` always has its own `intervention_actions` method, to
# add the `capacity_key` check above, so asking the default would credit
# every instance with discovering actions whether or not the one it wraps
# does. Asking the wrapped intervention reaches a wrapped `ContactTracing`'s
# own override too, which looks past its always-present forwarding method to
# what its action overrides.
discovers_actions(w::_CapacityWrapper) = discovers_actions(w.intervention)
offers_when_due(cc::CapacityConstrained) =
    acts_on_population(cc.intervention) &&
    !(cc.budget_per_period isa Real && isinf(cc.budget_per_period))
time_aware(w::_CapacityWrapper) = time_aware(w.intervention)
resolves_under_capacity(w::_CapacityWrapper) = resolves_under_capacity(w.intervention)
has_competing_risk(::_CapacityWrapper) = true
# Asked for its actions on every settled case even when the intervention it
# wraps proposes none, so that wrapping one with nothing to ration fails when
# the run starts rather than going unrationed (see `intervention_actions`),
# unless it instead rations through `resolve_individual!` and `reset!`, as
# `Isolation` does (`resolves_under_capacity`). That seam needs no candidates
# or contacts, and routing it through the action funnel too would only cost a
# contactless model (`HomogeneousProcess`, `MixingProcess`) a spurious warning
# that it has nothing for `Isolation` to act on.
function proposes_actions(w::_CapacityWrapper)
    acts_on_population(w) && return false
    return !resolves_under_capacity(w.intervention)
end

# Asking for the resource key first makes a wrapped intervention that has none,
# and so cannot be rationed, fail when its actions are first sought.
function intervention_actions(w::_CapacityWrapper, state, candidates)
    capacity_key(w.intervention)
    return intervention_actions(w.intervention, state, candidates)
end

"""
    capacity_usage(cc::CapacityConstrained, state::SimulationState,
                   at = state.max_infection_time, key = nothing) -> (used, available)

The number of doses (or other units of capacity) dated by day `at`, and the
number that could have been given by then. The default is the end of a
simulation, or the point `state` has reached. The doses are those recorded on
people and those a budgeted [`MassVaccination`](@ref) gave from its population
ledger. With [`CarryOver`](@ref) (the default) both count the
whole outbreak: `available` is `budget_per_period` for every period begun so
far, each read off its own start when `budget_per_period` is a schedule, and
`used` counts every dose dated no later than it. With [`ExpireUnused`](@ref)
both refer to the current period only: `available` is `budget_per_period` at
this period's own start, and `used` counts the doses dated within it,
including one given in that period by another intervention sharing the same
capacity.

`key` selects which budget to report when a [`PerGroup`](@ref) budget splits
`cc` into one per group: the name of the group. The default, `nothing`, is the
one budget shared by everyone.
"""
function capacity_usage(
        cc::CapacityConstrained, state::SimulationState, at::Real = state.max_infection_time,
        key = nothing
    )
    return _capacity_usage(cc, state, at, key)
end

# ── Delegation of every other hook ────────────────────────────────────

# `keep_active` is inherited from `InterventionWrapper`'s plain forwarding:
# a ring's growth spends no budget, so capacity has nothing to gate there.

# Tracing's own bookkeeping (who was reached, and from when) runs
# unconditionally, so that ring growth and later eligibility checks, decided
# before any action is admitted, see it; only the follow-up action it
# proposes (see `_trace_action`) is rationed. `state.scratch` passes this
# wrapper down to the span of the wrapped intervention's own
# `trace_contacts!` call, which admits through it instead of itself (see
# `admit_trace_actions!`). This composes with `Scheduled` in either order, as
# a dose already does.
function trace_contacts!(w::_CapacityWrapper, state, infector, contacts, not_before = nothing)
    key = (:trace_admitter, _innermost(w))
    _with_scratch(state, key, w) do
        if not_before === nothing
            trace_contacts!(w.intervention, state, infector, contacts)
        else
            trace_contacts!(w.intervention, state, infector, contacts, not_before)
        end
    end
    return nothing
end

# An intervention that sets its own effect, as `Isolation` does, is rationed
# after the effect is written: `_ration_own_effect!` undoes it if it does not
# fit; a `HeldCapacity` also records the stay. An intervention that writes no
# effect in `resolve_individual!` (a dose) goes through the action funnel.
function resolve_individual!(w::_CapacityWrapper, ind, state)
    _with_scratch(state, (:trace_admitter, _innermost(w)), _admitter(w, state)) do
        resolve_individual!(w.intervention, ind, state)
    end
    resolves_under_capacity(w.intervention) && _ration_own_effect!(w, ind, state)
    return nothing
end
function on_late_trace!(w::_CapacityWrapper, ind, state)
    _moving_effect(w, ind, state) do
        before = standing_effect(w.intervention, ind)
        _late_trace_or_keep!(
            () -> _with_scratch(state, (:trace_admitter, _innermost(w)), _admitter(w, state)) do
                on_late_trace!(w.intervention, ind, state)
            end,
            () -> resolves_under_capacity(w.intervention) && _ration_own_effect!(w, ind, state),
            w, ind, state
        )
        # Most late traces leave the effect as it stood, with nothing to count again.
        standing_effect(w.intervention, ind) === before || _refile_use!(w, ind, state)
    end
    return nothing
end

# A `Scheduled` outside this wrapper that is already admitting stays the one
# the actions are offered to: it checks the schedule and passes them on.
function _admitter(w::_CapacityWrapper, state)
    outer = get(state.scratch, (:trace_admitter, _innermost(w)), nothing)
    return outer isa Scheduled ? outer : w
end

# What a wrapper that holds a place for the effect must know while a late trace
# may move that effect: see `HeldCapacity`.
_moving_effect(f, ::_CapacityWrapper, ind, state) = f()
function reinstate_effect!(w::_CapacityWrapper, ind, state, effect)
    reinstate_effect!(w.intervention, ind, state, effect)
    _refile_use!(w, ind, state)
    return nothing
end

# An effect withdrawn and put back between two admissions has left the running
# count, which only looks for new uses among people added since it last ran.
_refile_use!(::_CapacityWrapper, ind, state) = nothing
function _refile_use!(cc::CapacityConstrained, ind, state)
    _capacity_used(get(ind.state, capacity_key(cc.intervention), nothing)) || return nothing
    _record_capacity_use!(_capacity_cache(cc, state), ind, state)
    return nothing
end
_ration_own_effect!(cc::CapacityConstrained, ind, state) =
    _reset_unless_within_budget!(cc, ind, state)

# As `_dose_times`, but restricted to `excluded`'s own resource
# and leaving out `excluded`'s own record: used to judge whether admitting
# the effect `resolve_individual!` just wrote on `excluded` keeps every
# period within budget, which must not count that same use twice.
function _dose_times(cc::CapacityConstrained, state, excluded::Individual)
    resource = _resource_of(cc, excluded, state)
    times = Float64[]
    for (ind, r, t) in _capacity_uses(cc, state)
        ind.id == excluded.id && continue
        r == resource || continue
        push!(times, t)
    end
    sort!(times)
    return times
end

# Undo the effect `resolve_individual!` just wrote on `ind` unless it fits
# the budget at its own date, the same check a proposed action's own date
# goes through. An effect that never ran (the capacity key not actually set
# on `ind`, for instance when a quarantine `Isolation` is layered over, which
# is not its own effect) has nothing to check.
function _reset_unless_within_budget!(cc::CapacityConstrained, ind::Individual, state)
    key = capacity_key(cc.intervention)
    _capacity_used(get(ind.state, key, nothing)) || return nothing
    t = intervention_time(cc.intervention, ind)
    isfinite(t) || return nothing
    times = _dose_times(cc, state, ind)
    own = _for_resource(cc, _resource_of(cc, ind, state))
    _fits_budget(own, times, Float64[], t) || reset!(cc.intervention, ind)
    return nothing
end
