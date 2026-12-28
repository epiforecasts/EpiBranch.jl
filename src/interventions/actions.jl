"""
    InterventionAction(individual, time, effect!; claim! = nothing)

A proposed action of an intervention (such as giving one dose) on
`individual` at day `time`, which [`Scheduled`](@ref) and
[`CapacityConstrained`](@ref) can accept or turn down before it happens.

For extension authors: acceptance happens on the current simulation clock,
against the state as it then stands. `effect!(individual, time, state)` runs
the action itself: then and there outside a continuous-time race, or on the
race's own event queue within one, against the state as it stands once
`time` arrives rather than as it stood at acceptance. It may return a vector
of further `InterventionAction`s in place of `nothing` (exactly
[`intervention_actions`](@ref)'s own shape), admitted through the same
funnel the first one was, so an effect can schedule what follows from it:
releasing a bed once a stay ends, or renewing an offer after a delay, rather
than needing a second action proposed and accepted up front. Anything else
`effect!` returns, such as the value Julia gives back from a bare
assignment, is simply discarded rather than mistaken for one.

Proposing an action must not record anything; only an accepted one may.
`claim!(individual, time, state)` runs once, at acceptance, on whichever
simulation clock acceptance falls on, for when a later proposal needs to
read something back straight away rather than wait for a deferred `effect!`.
An effect limited by capacity sets its intervention's [`capacity_key`](@ref
EpiBranch.capacity_key) only when it uses up capacity.
"""
struct InterventionAction{I, T, F, C}
    individual::I
    time::T
    effect!::F
    claim!::C
end
InterventionAction(individual, time, effect!; claim! = nothing) =
    InterventionAction(individual, time, effect!, claim!)

# Look up deferred action targets in the population being continued to ensure
# that actions affect individuals in that population when continuing a copy.
struct _DeferredAction{T, F}
    individual_id::Int
    time::T
    effect!::F
end
_DeferredAction(action::InterventionAction) =
    _DeferredAction(action.individual.id, action.time, action.effect!)

"""
    intervention_actions(intervention, state, candidates)

The actions (such as doses) an intervention proposes for `candidates`, as
[`InterventionAction`](@ref EpiBranch.InterventionAction)s, so that each one
can be checked before it happens. An intervention may widen the candidates,
for example to everyone in their groups. Return `nothing`, the default, when
the intervention has no actions.

The simulation calls it once per case, after every intervention's
[`trace_contacts!`](@ref) for that case, so a producer can read what tracing
wrote. It passes the case and the people [`action_candidates`](@ref
EpiBranch.action_candidates) chooses, by default the contacts the case can
still reach, and admits only actions dated no earlier than the case's
infection time. A model whose contacts are created as they are drawn, such as
a branching process, also calls it each time it creates a contact, with that
contact alone as the candidate, for an intervention declaring
[`needs_contacts`](@ref) `= false`, and admits that contact's actions at any
finite time, since nothing about the new person is settled yet.
[`Scheduled`](@ref) and [`CapacityConstrained`](@ref) admit the actions
through their own gates.
"""
intervention_actions(::AbstractIntervention, state, candidates) = nothing

"""
    action_cache(individual)

For extension authors: the per-person store of random draws made when
proposing actions (see [`action_draw!`](@ref EpiBranch.action_draw!)). An
intervention can also keep its own records there, such as which proposal a
decision was made under. It does not appear in the line list.
"""
function action_cache(individual)
    return get!(individual.state, :_intervention_actions) do
        Dict{Any, Any}()
    end
end

# Cache-key wrapper that `deepcopy` shares between copies.
struct _SharedKey{I}
    intervention::I
end
Base.deepcopy_internal(k::_SharedKey, ::IdDict) = k
Base.:(==)(a::_SharedKey, b::_SharedKey) = a.intervention === b.intervention
Base.hash(k::_SharedKey, h::UInt) = hash(objectid(k.intervention), h)

_action_key(iv, tags...) = (_SharedKey(iv), tags...)

"""
    action_draw!(sample, individual, key)

Draw `sample()` once for this person and action `key`, and return the same
value whenever the action is proposed again, so a person turned down
(for example by a coverage draw) stays turned down. Use different keys for
different visits or doses. The stored draws do not appear in the line list.
"""
function action_draw!(sample, individual, key)
    return get!(sample, action_cache(individual), key)
end

"""
    apply_actions!(intervention, state, candidates)

Propose the intervention's actions for `candidates` and perform those that
its [`Scheduled`](@ref) and [`CapacityConstrained`](@ref) settings accept.
Both check each action's own day: a schedule against its start and end, and
capacity against the budget of the period that day falls in. A person turned
down may be offered the action again later, with the same random draws. The
intervention itself leaves out actions already performed.
"""
function apply_actions!(iv, state, candidates)
    actions = intervention_actions(iv, state, candidates)
    actions === nothing && throw(ArgumentError("$(typeof(iv)) does not declare actions"))
    admit_actions!(iv, state, actions)
    return nothing
end

function admit_actions!(iv::AbstractIntervention, state, actions, admitter = iv)
    for action in actions
        isfinite(action.time) || continue
        action.claim! === nothing || action.claim!(action.individual, action.time, state)
        _run_action!(admitter, state, action)
    end
    return nothing
end

# An accepted action's effect runs now by default, or, within a
# continuous-time race, is handed to the race's own event queue to run at
# `action.time` instead. Only `_sellke_race!` installs a sink, for the span
# of its own per-case offer and of running a queued action (see
# `_with_action_sink`); every other caller of `admit_actions!` keeps
# running the effect the moment it is admitted. `admitter` is threaded down
# unchanged from the intervention `actions` was first offered to, past any
# `Scheduled` or `CapacityConstrained` wrapping it; a further action an
# effect returns is therefore gated by the same schedule and budget the
# first one was, rather than by whichever layer happened to call
# `admit_actions!` last.
const _ACTION_SINK_KEY = :_action_sink
# `state` is usually a `SimulationState`, but `apply_actions!` is public and
# documented to work against the minimal state a custom effect itself reads
# (see the extending guide), which need not hold a `scratch` of its own.
_action_sink(state) = hasproperty(state, :scratch) ? get(state.scratch, _ACTION_SINK_KEY, nothing) : nothing

function _run_action!(admitter, state, action)
    sink = _action_sink(state)
    if sink !== nothing
        sink(action, admitter)
        return nothing
    end
    _fire_action!(admitter, state, action)
    return nothing
end

# A queued action's own effect runs once its time comes, never through
# `_run_action!`, which would only hand it straight back to the sink that
# just dequeued it. A further action the effect returns is a fresh proposal,
# admitted through `admit_actions!`; it reaches the sink installed for the
# span of running this one (see `_with_action_sink`) if it is itself to be
# deferred.
function _fire_action!(admitter, state, action)
    further = action.effect!(action.individual, action.time, state)
    _is_further_actions(further) && admit_actions!(admitter, state, further, admitter)
    return nothing
end

function _fire_action!(admitter, state, action::_DeferredAction)
    person = individuals(state)[action.individual_id]
    return _fire_action!(admitter, state, InterventionAction(person, action.time, action.effect!))
end

# Only a vector of `InterventionAction`s, [`intervention_actions`](@ref)'s own
# return shape, is read as further actions to admit; anything else, `nothing`
# included, is left alone. An `effect!` written as a bare assignment, as
# Julia's own syntax encourages, returns the assigned value rather than
# `nothing`, and that value must not be mistaken for a further action.
_is_further_actions(::AbstractVector{<:InterventionAction}) = true
_is_further_actions(::Any) = false

"""
    _with_action_sink(f, state, sink)

Run `f()` with `sink` installed as `state`'s deferred-action sink, returning
what `f` returns, and restoring whatever was installed before once `f`
returns, throws, or is itself run re-entrantly (a dose action admitted while
another is still running). A continuous-time race calls this around each span
during which admitted actions belong on its own event queue.
"""
_with_action_sink(f, state, sink) = _with_scratch(f, state, _ACTION_SINK_KEY, sink)

"""
    _with_scratch(f, state, key, value)

Run `f()` with `state.scratch[key]` set to `value`, returning what `f`
returns, and put back whatever `key` held before (or remove it) once `f`
returns or throws.
"""
function _with_scratch(f, state, key, value)
    previous = get(state.scratch, key, nothing)
    state.scratch[key] = value
    try
        return f()
    finally
        previous === nothing ? delete!(state.scratch, key) :
            (state.scratch[key] = previous)
    end
end

function _action_in_schedule(s::Scheduled, action, state)
    return action.time >= s.start_time && _active_at(s, action.time, state, action)
end
# Whether every schedule around an intervention lets `action` through.
_in_schedules(iv, action, state) = true
_in_schedules(w::InterventionWrapper, action, state) =
    _in_schedules(wrapped_intervention(w), action, state)
_in_schedules(s::Scheduled, action, state) =
    _action_in_schedule(s, action, state) && _in_schedules(s.intervention, action, state)
function admit_actions!(s::Scheduled, state, actions, admitter = s)
    _checks_traces(state) || return admit_actions!(s.intervention, state, actions, admitter)
    selected = filter(a -> isfinite(a.time) && _admitted_by_schedule(s, a, state), actions)
    return admit_actions!(s.intervention, state, selected, admitter)
end

# A wrapper that turns an action down notes the span of days, from the first up
# to but not including the second, for which it would refuse again. A wrapper
# that notes nothing is taken to have refused that day alone.
const _REFUSED_SPAN_KEY = :_refused_span
function _note_refusal!(state, from, until)
    hasproperty(state, :scratch) && (state.scratch[_REFUSED_SPAN_KEY] = (from, until))
    return nothing
end

function _admitted_by_schedule(s::Scheduled, action, state)
    _action_in_schedule(s, action, state) && return true
    if action.time < s.start_time
        _note_refusal!(state, -Inf, s.start_time)
    elseif s.window !== nothing && action.time > s.window.stop
        _note_refusal!(state, action.time, Inf)
    end
    return false
end

# Each candidate action already names the day its dose would fall on, so it
# is checked against the budget of the period that day is in, not the clock
# of whichever case's call proposes it: a dose for day 12 can be committed
# before a case settled later asks for day 11, and either leaves the other's
# own day's budget untouched. A period exhausted by an earlier candidate
# therefore skips to the next-ranked one (`continue`, not `break`), which may
# fall in a different, still-open period.
function admit_actions!(cc::CapacityConstrained, state, actions, admitter = cc)
    isempty(actions) && return nothing
    key = capacity_key(cc.intervention)
    already_used = filter(a -> _capacity_used(get(a.individual.state, key, nothing)), actions)
    candidates = filter(a -> !_capacity_used(get(a.individual.state, key, nothing)), actions)
    _repeat_use_passes(cc.intervention) &&
        admit_actions!(cc.intervention, state, already_used, admitter)
    cache = _capacity_cache(cc, state)
    for a in already_used
        _record_capacity_use!(cache, a.individual, state)
    end
    isempty(candidates) && return nothing
    group_idxs, group_keys = _resource_groups(cc, state, [a.individual for a in candidates])
    for (idxs, group_key) in zip(group_idxs, group_keys)
        group = candidates[idxs]
        order = sortperm([cc.priority(a.individual, state) for a in group]; alg = MergeSort)
        times = get!(Vector{Float64}, cache.times, group_key)
        for i in order
            action = group[i]
            _capacity_used(get(action.individual.state, key, nothing)) && continue
            own = _for_resource(cc, group_key)
            if !_fits_budget(own, times, Float64[], action.time)
                refused = action
                action = refused_action(cc.on_refusal, own, times, action)
                if action === nothing
                    _note_refusal!(state, _refused_span(cc, own, times, refused.time)...)
                    continue
                end
            end
            admit_actions!(cc.intervention, state, [_filing_use(cc, action)], admitter)
            _capacity_used(get(action.individual.state, key, nothing)) || continue
            _record_capacity_use!(cache, action.individual, state, times)
        end
    end
    return nothing
end

# An effect that uses capacity sets `capacity_key` itself (see
# `InterventionAction`), and within a continuous-time race it runs only once
# the race's own queue reaches `action.time`, after the admission above has
# returned and found the flag still unset. The action handed down therefore
# files the use itself as soon as its effect has set the flag, updating the
# running count without a rescan. A dose, which records in `claim!`, is
# filed by the admission above and this then finds nothing left to do.
function _filing_use(cc::CapacityConstrained, action)
    key = capacity_key(cc.intervention)
    effect! = function (person, at, state)
        # An effect queued before the person's first use took effect finds
        # that use standing by the time it runs.
        _capacity_used(get(person.state, key, nothing)) &&
            !_repeat_use_passes(cc.intervention) && return nothing
        further = action.effect!(person, at, state)
        _capacity_used(get(person.state, key, nothing)) && _note_capacity_use!(state, key, person)
        return further
    end
    return InterventionAction(action.individual, action.time, effect!, action.claim!)
end

"""
    record_dose!(v::AbstractVaccination, person, at, state)

Record one dose of `v` on `person` at time `at`, drawing from `state.rng`,
skipping a `person` already recorded as vaccinated under `v`'s own
`dose_label`, and reconsidering a post-exposure abort
([`RingVaccination`](@ref)'s `post_exposure_efficacy`) against the dose just
given. The action protocol calls this through [`dose_action`](@ref); call it
directly to record a dose outside that protocol, for example from a custom
`trace_contacts!` or when seeding a dose before a run starts. A dose recorded
this way counts against any [`CapacityConstrained`](@ref) budget under `v`'s
dose label, exactly as one admitted through the action protocol does. Outside
a run, `state` can be anything with an `rng` field, such as
`(; rng = StableRNG(1))`.
"""
function record_dose!(v::AbstractVaccination, person, at, state)
    key = _vaccinated_key(dose_label(v))
    get(person.state, key, false) && return nothing
    _record_vaccination!(v, person, at, state.rng)
    _after_action_dose!(v, person, at, state.rng)
    _note_capacity_use!(state, key, person)
    return nothing
end

"""
    dose_action(v::AbstractVaccination, ind, time) -> InterventionAction

The [`InterventionAction`](@ref) that gives `ind` one dose of `v` at `time`
via [`record_dose!`](@ref), exactly as the built-in vaccinations do. A custom
vaccination's own [`intervention_actions`](@ref) method returns one of these
per candidate it will dose, so [`Scheduled`](@ref) and
[`CapacityConstrained`](@ref) admit it the same way they admit a
[`MassVaccination`](@ref) dose. The dose is recorded in `claim!`, at
acceptance, just as [`RingVaccination`](@ref) and [`GroupVaccination`](@ref)
already record their own doses, so a candidate's `_vaccinated_key` and
`capacity_key` are set before the same case's later candidates, or a later
case, can be checked against them, rather than waiting for the event queue
of a continuous-time race to reach `time`.
"""
function dose_action(v::AbstractVaccination, ind, time)
    claim! = (person, at, state) -> record_dose!(v, person, at, state)
    return InterventionAction(ind, time, (person, at, state) -> nothing; claim! = claim!)
end

_after_action_dose!(::AbstractVaccination, ind, time, rng) = nothing
function _after_action_dose!(rv::RingVaccination, ind, time, rng)
    _maybe_positive(rv.post_exposure_efficacy) && _abort_infection!(rv, ind, time, rng)
    return nothing
end

"""
    may_revise(intervention, prior_trigger, new_trigger) -> Bool

Whether a dose already accepted under `prior_trigger` may be moved to
`new_trigger`, found later. The default is `false`: an accepted dose keeps its
date. [`GroupVaccination`](@ref) and [`RingVaccination`](@ref) allow the move
when `new_trigger` is earlier, since in continuous-time models a group's
earliest eligible case, or a contact's earliest trace, may only be found
after a later one."""
may_revise(::AbstractIntervention, prior_trigger, new_trigger) = false
may_revise(::GroupVaccination, prior_trigger, new_trigger) = new_trigger < prior_trigger
may_revise(::RingVaccination, prior_trigger, new_trigger) = new_trigger < prior_trigger

"""
    may_move_dose(vaccination, recorded_time, new_time) -> Bool

Whether a revision from [`revisable_dose_action`](@ref) moves a dose recorded at
`recorded_time` to `new_time`. The default is `true`; [`GroupVaccination`](@ref)
and [`RingVaccination`](@ref) allow only an earlier `new_time`.
"""
may_move_dose(::AbstractVaccination, recorded_time, new_time) = true
may_move_dose(::GroupVaccination, recorded_time, new_time) = new_time < recorded_time
may_move_dose(::RingVaccination, recorded_time, new_time) = new_time < recorded_time

_trigger_cache_key(v::AbstractVaccination) = _action_key(v, :trigger)

# A dose reads whether its candidate already has one, and from where, to
# decide whether it is a first dose or a revision (see the two
# `intervention_actions` methods below), so recording it must not wait for a
# continuous-time race to reach its own day: it runs as `claim!`, at
# acceptance, on whichever clock acceptance falls on, exactly as a dose
# always has. `effect!` is a no-op only because nothing about a dose depends
# on the state a later day brings. An action that does depend on that later
# state needs no `claim!` at all; it simply runs its own `effect!` there
# instead (see `InterventionAction`).
#
"""
    revisable_dose_action(v::AbstractVaccination, ind, trigger, time) -> InterventionAction

Like [`dose_action`](@ref), but for someone already dosed it moves
`:vaccination_time` to `time` and redraws the delay to immunity when
[`may_move_dose`](@ref) allows it. A first dose is recorded as
[`record_dose!`](@ref) does.
"""
function revisable_dose_action(v::AbstractVaccination, ind, trigger, time)
    label = dose_label(v)
    claim! = function (person, at, state)
        if get(person.state, _vaccinated_key(label), false)
            may_move_dose(v, person.state[_vaccination_time_key(label)], at) ||
                return nothing
            person.state[_vaccination_time_key(label)] = at
            person.state[_immunity_time_key(label)] = at +
                _sample_time(
                delay_to_immunity(v), stream(state.rng, person.id, (label, :moved_dose)), person
            )
            _note_capacity_use!(state, _vaccinated_key(label), person)
        elseif is_settled(state, person)
            # Skip the symptom-protection draw, which could remove an onset already acted on.
            _record_vaccination!(v, person, at, state.rng; symptoms = false)
            _note_capacity_use!(state, _vaccinated_key(label), person)
        else
            record_dose!(v, person, at, state)
        end
        action_cache(person)[_trigger_cache_key(v)] = trigger
        return nothing
    end
    return InterventionAction(ind, time, (person, at, state) -> nothing, claim!)
end

# A dose is proposed as an action: there is no `intervention_time` to undo
# and no effect written in `resolve_individual!`. Each type declares these
# rather than `AbstractVaccination`, because a vaccination written outside the
# package is checked against its own methods.
for T in (RingVaccination, GroupVaccination, MassVaccination)
    @eval time_aware(::$T) = false
    @eval resolves_under_capacity(::$T) = false
    @eval discovers_actions(::$T) = true
    @eval has_competing_risk(::$T) = true
end

# Acceptance is drawn once per person, the delay once per trigger.
_dose_delay!(v, ind, state, trigger) =
    action_draw!(ind, _action_key(v, :delay, trigger)) do
    _sample_time(v.dose_delay, stream(state.rng, ind.id, (dose_label(v), :dose_delay)), ind)
end

_accepts!(v, ind, state) =
    action_draw!(ind, _action_key(v, :acceptance)) do
    _covers(v.coverage, ind, stream(state.rng, ind.id, (dose_label(v), :acceptance)))
end

function intervention_actions(rv::RingVaccination, state, candidates)
    actions = InterventionAction[]
    label = dose_label(rv)
    for ind in candidates
        is_traced(ind) || continue
        trace_t = haskey(ind.state, :trace_time) ? ind.state[:trace_time] :
            min(_recorded_isolation_time(ind), traced_isolation_time(ind))
        prior = get(action_cache(ind), _trigger_cache_key(rv), nothing)
        applied = get(ind.state, _vaccinated_key(label), false)
        # Gated on `applied` alone: `_withdraw_dose!` clears it on a dose
        # outside the window, but leaves `prior` in the cache. A withdrawn
        # candidate must therefore retake the genuine first-dose branch
        # below, not be read as already having one.
        if applied
            if _maybe_positive(rv.post_exposure_efficacy) && !is_settled(state, ind)
                # Reconsider protection at this exposure without recording a new dose.
                effect! = (person, at, st) -> _abort_infection!(
                    rv, person, person.state[_vaccination_time_key(label)], st.rng
                )
                push!(actions, InterventionAction(ind, state.max_infection_time, effect!))
            end
            if isfinite(trace_t) && prior !== nothing && may_revise(rv, prior, trace_t)
                delay = _dose_delay!(rv, ind, state, trace_t)
                time = trace_t + delay
                # An earlier date must still follow the dose this one requires.
                _has_required_dose(rv, ind, time) &&
                    push!(actions, revisable_dose_action(rv, ind, trace_t, time))
            end
            continue
        end
        isfinite(trace_t) || continue
        delay = _dose_delay!(rv, ind, state, trace_t)
        time = trace_t + delay
        isfinite(time) || continue
        _has_required_dose(rv, ind, time) || continue
        window = action_draw!(ind, _action_key(rv, :eligibility_window)) do
            _sample_time(
                rv.eligibility_window,
                stream(state.rng, ind.id, (label, :eligibility_window)), ind
            )
        end
        _within_window(window, ind, time) || continue
        accepted = _accepts!(rv, ind, state)
        accepted && push!(actions, revisable_dose_action(rv, ind, trace_t, time))
    end
    return actions
end

function intervention_actions(gv::GroupVaccination, state, candidates)
    actions = InterventionAction[]
    rec = _group_offers(gv, state)
    groups_here = Any[]
    for ind in candidates
        group = get(ind.state, gv.group_key, nothing)
        group === nothing && continue
        _note_trigger!(rec, gv, state, ind, group)
        group in groups_here || push!(groups_here, group)
    end
    # `allowed` stops a revised dose reaching a settled member outside the
    # `candidates` of this call.
    allowed = Set(ind.id for ind in candidates)
    label = dose_label(gv)
    for group in groups_here
        trigger = get(rec.trigger, group, Inf)
        isfinite(trigger) || continue
        queue = _queued_members(rec, gv, state, group)
        kept = Int[]
        for id in queue
            ind = individuals(state)[id]
            prior = get(action_cache(ind), _trigger_cache_key(gv), nothing)
            if prior !== nothing || get(ind.state, _vaccinated_key(label), false)
                # A settled member's dose keeps its date. A member still
                # pending in a continuous-time race (or the member being
                # settled mid-round) can still move to an earlier trigger.
                (prior !== nothing && !is_settled(state, ind) && may_revise(gv, prior, trigger)) ||
                    continue
                push!(kept, id)
                id in allowed || continue
                delay = _dose_delay!(gv, ind, state, trigger)
                push!(actions, revisable_dose_action(gv, ind, trigger, trigger + delay))
                continue
            end
            get(ind.state, _coverage_declined_key(label), false) && continue
            # A settled member outside `candidates` cannot be reached.
            (id in allowed || !is_settled(state, ind)) || continue
            if !_accepts!(gv, ind, state)
                ind.state[_coverage_declined_key(label)] = true
                continue
            end
            # Kept until a dose is recorded. A dose that was turned down
            # (for capacity, say) is offered again on a later call.
            push!(kept, id)
            delay = _dose_delay!(gv, ind, state, trigger)
            push!(actions, revisable_dose_action(gv, ind, trigger, trigger + delay))
        end
        rec.queue[group] = kept
    end
    return actions
end

function intervention_actions(mv::MassVaccination, state, candidates)
    actions = InterventionAction[]
    label = dose_label(mv)
    for ind in candidates
        get(ind.state, _vaccinated_key(label), false) && continue
        get(ind.state, _coverage_declined_key(label), false) && continue
        time = action_draw!(ind, _action_key(mv, :time)) do
            _sample_time(
                mv.eligibility_time, stream(state.rng, ind.id, (label, :eligibility_time)), ind
            )
        end
        isfinite(time) || continue
        accepted = _accepts!(mv, ind, state)
        if accepted
            push!(actions, dose_action(mv, ind, time))
        else
            ind.state[_coverage_declined_key(label)] = true
        end
    end
    return actions
end

"""
    acts_on_population(intervention) -> Bool

Whether this intervention's actions belong to the whole population rather
than to a case's contacts or group. On the race,
[`intervention_actions`](@ref) is then called once, before any case settles,
with every member as a candidate, and for each contact a branching process
creates, instead of per settled case. Return `true`
only if proposing an action needs nothing a case's settlement would supply:
no infection time, no exposure, no settled state. The default is `false`.

[`MassVaccination`](@ref) declares it: each person's dosing time comes from
their own `eligibility_time`, not from who infected whom, so the whole
rollout can be decided upfront. A dose dated later in the simulation still
protects correctly, because the per-contact competing risk is checked against
the recorded dose time when a candidate infection is popped, not when it was
proposed.
"""
acts_on_population(::AbstractIntervention) = false
acts_on_population(::MassVaccination) = true

"""
    needs_contacts(intervention) -> Bool

Whether this intervention's actions need the model to name each case's
contacts. The race narrows `intervention_actions`'s candidates to a case and
the people it can still reach, through
[`supplies_contacts`](@ref EpiBranch.supplies_contacts); on a
model that names none, such as one with its own simulation loop, an
intervention that needs them is never offered them. The default is `true`, matching
[`RingVaccination`](@ref), whose candidates come from walking the contact
graph. [`GroupVaccination`](@ref) declares `false`: its candidates are a
case's group, found through its `group_key`, not through any contact. A
branching process offers an intervention declaring `false` each contact as it
creates it, too, so a group's dose reaches a member created after it.
"""
needs_contacts(::AbstractIntervention) = true
needs_contacts(::GroupVaccination) = false

# Whether a model must record each case's contacts for this intervention,
# because the intervention traces them or proposes actions that need them.
# Every route that records contacts uses this test.
_reads_contacts(iv) = traces_contacts(iv) || (proposes_actions(iv) && needs_contacts(iv))

# Whether `id` belongs to this race and the race has not finalised it yet, so
# that an action may still reach it. `pos` is the race's id-to-index map into
# `members`; a caller with no map walks the members instead, which is what the
# map exists to avoid on the race's own path.
function _pending(id, members, processed, pos)
    if pos === nothing
        k = findfirst(==(id), members)
        return k !== nothing && !processed[k]
    end
    k = get(pos, id, 0)
    return k != 0 && !processed[k]
end

"""
    action_candidates(intervention, state, current, traced, is_pending, members, contacts)

The people to offer `intervention`'s actions to once `current`'s infection is
settled. The default is `current` and the contacts it can still reach: those
tracing reached from it where there was tracing, otherwise its direct
contacts.
[`GroupVaccination`](@ref) writes its own method, offering the members of
`current`'s group instead. [`RingVaccination`](@ref) has its own method as
well, which also offers the traced contacts that have already settled, so that
a trace found later but dated earlier can move their dose.

`traced` is the set tracing reached, or `nothing` if there was no tracing. A
ring wider than one step reaches people who are not `current`'s direct
contacts; a list built from `current`'s contacts alone would miss them.
`is_pending(id)` reports whether `id` has not yet been settled, so an action
may still reach it. `members` are the ids of everyone in the run, and
`contacts(id, state)` yields the contacts of the case `id`. An intervention
choosing its own candidates usually needs only `current`, `traced` and
`is_pending`; it walks `members` only if it can reach anyone in the run,
which costs the size of the run on every settled case.

Write a method of this function for an intervention whose candidates are not
the case and its contacts.
"""
function action_candidates(
        iv::AbstractIntervention, state, current, traced, is_pending, members, contacts
    )
    return _reached_candidates(state, current, traced, is_pending, contacts)
end

function action_candidates(
        gv::GroupVaccination, state, current, traced, is_pending, members, contacts
    )
    candidates = [current]
    group = get(current.state, gv.group_key, nothing)
    group === nothing && return candidates
    rec = _group_offers(gv, state)
    _note_trigger!(rec, gv, state, current, group)
    isfinite(get(rec.trigger, group, Inf)) || return candidates
    # Visit only the members still queued.
    for id in _queued_members(rec, gv, state, group)
        id == current.id && continue
        is_pending(id) || continue
        push!(candidates, individuals(state)[id])
    end
    return candidates
end

function action_candidates(
        rv::RingVaccination, state, current, traced, is_pending, members, contacts
    )
    return _reached_candidates(state, current, traced, is_pending, contacts, true)
end

# `current` and the contacts it can still reach.
function _reached_candidates(state, current, traced, is_pending, contacts, settled = false)
    candidates = [current]
    # The walk's own reach where there was one: a ring of depth above 1 grows
    # past `current`'s neighbours, and those members are the ones it traced.
    if traced === nothing
        contacts === nothing && return candidates
        traced = (c isa Tuple ? c[1] : c for c in contacts(current.id, state))
    end
    for cid in traced
        (settled || is_pending(cid)) || continue
        push!(candidates, individuals(state)[cid])
    end
    return candidates
end

function _apply_case_actions!(
        state, current, interventions, members, processed,
        contacts::C = nothing, pos = nothing, traced = nothing
    ) where {C}
    is_pending = id -> _pending(id, members, processed, pos)
    # Finalised cases have already generated proposals. A new action may
    # affect the current case and pending people, but must not revise earlier
    # cases — `action_candidates` is what keeps each intervention within
    # that boundary while choosing its own, much smaller, set of people to
    # visit. The caller passes only the interventions that propose actions
    # (`proposes_actions`).
    for iv in interventions
        # `needs_contacts` rather than `contacts !== nothing` alone, so an
        # intervention that needs no contacts (`GroupVaccination`) still
        # runs on a model that names none, even alongside one that does
        # need them.
        needs_contacts(iv) && contacts === nothing && continue
        candidates = action_candidates(
            iv, state, current, traced, is_pending, members, contacts
        )
        allowed = Set(ind.id for ind in candidates)
        actions = intervention_actions(iv, state, candidates)
        actions === nothing && continue
        selected = filter(
            a -> a.individual.id in allowed &&
                a.time >= state.max_infection_time, actions
        )
        admit_actions!(iv, state, selected)
    end
    # `current`'s own round of discovery is done: mark it settled only now,
    # after the loop above, so a policy consulting `is_settled` during this
    # same round (an admitted dose of `current`'s own being reconsidered by
    # a trigger `current` itself just supplied) still sees it as pending.
    current.state[:_settled] = true
    return nothing
end

# Offer every intervention declaring `acts_on_population` its actions once,
# with every one of `members` as a candidate, before a network or household
# race processes any of them. An intervention with no `intervention_actions`
# method of its own contributes nothing, the same as `_apply_case_actions!`
# does for the per-case path. Every member is a candidate by definition, so
# this realises the whole population on a lazily populated model (see
# `EpiBranch.lazily_populate!`): offering a dose to everyone and creating
# people only once the outbreak reaches them do not mix.
function _apply_population_actions!(
        state, interventions, members, sink = nothing
    )
    any(acts_on_population, interventions) || return nothing
    candidates = [_realised!(state, id) for id in members]
    for iv in interventions
        acts_on_population(iv) || continue
        actions = intervention_actions(iv, state, candidates)
        actions === nothing && continue
        if sink === nothing || !offers_when_due(iv)
            admit_actions!(iv, state, actions)
            continue
        end
        # A budgeted campaign is offered per dose date, to those still susceptible then.
        # Deferring to the date needs a race that supplies a `sink`. People created
        # during a run are admitted at once.
        due = Dict{Any, Vector{eltype(actions)}}()
        for a in actions
            isfinite(a.time) && push!(get!(due, a.time, eltype(actions)[]), a)
        end
        for t in sort!(collect(keys(due)))
            batch = due[t]
            still_susceptible = (_, _, _) -> filter(a -> !is_infected(a.individual), batch)
            sink(InterventionAction(first(batch).individual, t, still_susceptible), iv)
        end
    end
    return nothing
end

"""
    offers_when_due(intervention) -> Bool

Whether the actions of an [`acts_on_population`](@ref
EpiBranch.acts_on_population) intervention are offered on each action's own
date, to those still susceptible then, instead of being admitted at once. A
person already infected by that date is dropped and uses none of a limited
resource. People whose actions share a date are offered together, in the
order `intervention_actions` returned them. Define
`EpiBranch.offers_when_due(::MyWrapper) = true` for a wrapper of your own that
rations such a resource. The default is `false`: actions are admitted before
the race starts. A wrapper asks the intervention it wraps;
[`CapacityConstrained`](@ref) answers `true` only for a finite
`budget_per_period`.
"""
offers_when_due(::AbstractIntervention) = false

# Offer a person a branching process has just created to `interventions`, those
# the race found proposing actions that need no named contacts. `GroupVaccination` finds its
# candidates through a case's group, which a contact joins only once it exists,
# so without this a group's dose would never reach a member created after it.
# Nothing about the new person is settled yet, so an action dated before the
# clock, such as the dose its group was given, is admitted as it stands.
function _apply_creation_actions!(state, interventions, contact)
    for iv in interventions
        actions = intervention_actions(iv, state, [contact])
        actions === nothing && continue
        admit_actions!(iv, state, filter(a -> a.individual.id == contact.id, actions))
    end
    return nothing
end
