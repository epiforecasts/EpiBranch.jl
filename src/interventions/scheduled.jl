"""
    Scheduled(intervention; start_time = nothing, end_time = nothing,
              start_after_cases = nothing, start_after = nothing)
    Scheduled(intervention, condition)

Start (and optionally stop) an intervention at a given day or once the
outbreak has reached a given number of cases, for example a policy introduced
two weeks into an outbreak.

# Examples
```julia
iso = Isolation(delay = Exponential(2.0), duration = 7.0)

# Isolation from day 14
Scheduled(iso; start_time = 14.0)

# Tracing once there have been 50 cases
Scheduled(
    ContactTracing(
        probability = 0.5, delay = Exponential(1.0),
        action = Quarantine(duration = 7.0),
    );
    start_after_cases = 50,
)

# Isolation between days 10 and 30
Scheduled(iso; start_time = 10.0, end_time = 30.0)

# Isolation once 20 cases have been reported
Scheduled(iso; start_after = ReportedCases(20))

# Isolation from seven days after the fifth reported case
Scheduled(iso; start_after = After(ReportedCases(5), 7.0))

# Any condition on the simulation, here from the third generation on
Scheduled(iso, state -> state.current_generation >= 3)
```

# Arguments
- `start_time`, `end_time`: days (as decimals, such as `14.0`) between which
  the intervention acts, read against the day the action itself falls on
  (a case's isolation, a contact's trace) rather than the case's infection
  time, exactly as a scheduled vaccination's dose is checked against its own
  date.
- `start_after_cases`: number of infections after which it acts, counting
  every infection as it happens, whether or not it is ever reported.
- `start_after`: a trigger such as [`ReportedCases`](@ref), which counts only
  cases reported by that day, or [`Infections`](@ref). `start_after_cases = n`
  is the same as `start_after = Infections(n)`. Wrap one in [`After`](@ref)
  to start a fixed delay after it opened, or write one that reads an
  admitted [`InterventionAction`](@ref EpiBranch.InterventionAction)'s own
  individual, through the three-argument [`is_triggered!`](@ref), to gate it
  by group rather than by the whole population.
- `condition`: a function of the simulation state returning `true` while the
  intervention should act.

Give at least one; several keywords must all hold. An isolation or trace
dated before `start_time`, or after `end_time`, is undone with
[`reset!`](@ref EpiBranch.reset!): with `start_time = 10.0`, a case infected
on day 8 whose symptoms begin on day 9, with a 2-day delay putting their
isolation on day 11, is isolated after all, even though they were infected
before the policy began.

Isolation and quarantine already in place end when the schedule ends (after
`end_time`, or once `condition` returns `false`), whatever `duration` they
were given, on every transmission model. Only protection the intervention
keeps, such as vaccination, continues (see
[`persistent_competing_risks`](@ref EpiBranch.persistent_competing_risks)).
Everyone still records the intervention's starting information, such as "not
isolated", before it starts.

A finite isolation or quarantine `duration` can end it before the schedule
does, never later.

For extension authors: an intervention that proposes its actions through
[`intervention_actions`](@ref EpiBranch.intervention_actions) has each action
checked against the schedule at the action's own time (seen by the condition
as `state.max_infection_time`). Among the rest, one that defines its own
[`intervention_time`](@ref EpiBranch.intervention_time) is run whether or not
the schedule is active at the case's or contact's own clock, and its effect
undone with [`reset!`](@ref EpiBranch.reset!) once `intervention_time` is
checked against the condition the same way, with `state.max_infection_time`
moved to that time for the check; a trigger that reads other population-wide
state, such as [`ReportedCases`](@ref), sees it as it stands now, not as it
will once that time comes, the same approximation a scheduled vaccination's
dose already accepts. An intervention relying on the default `intervention_time`
(`-Inf`) is instead skipped outright while the schedule is inactive at that
clock, as every hook always was: `intervention_time` comes paired with a
`reset!` that undoes whatever it names, and without one there is nothing to
correct the effect with afterwards.
"""
struct Scheduled{I <: AbstractIntervention, F, T <: Tuple, W} <: InterventionWrapper
    intervention::I
    condition::F
    start_time::Float64
    # Whether the active window can close again once open. Of the conditions
    # the keyword constructor builds, `start_time` and `start_after_cases`
    # only ever open; `end_time`, and a `start_after` trigger whose
    # `trigger_can_lapse` is `true`, can withdraw an effect already
    # delivered. An opaque predicate is assumed to.
    can_lapse::Bool
    # The `start_after` triggers, kept so that the composition checks can ask
    # each what it needs of the progression; see `required_transitions`. The
    # condition itself is an opaque closure. Empty for every other form.
    triggers::T
    # Whether `intervention` has its own `intervention_time`, computed once
    # here rather than asked on every call. See [`time_aware`](@ref).
    time_aware::Bool
    # The gate as a `ClockWindow` when it is only a `start_time`/`end_time` and a
    # number of infections; `nothing` otherwise.
    window::W
end

# The start condition reads the clock or case count of the population.
gates_on_population_clock(::Scheduled) = true

# The days between which a `Scheduled` built from `start_time` and
# `end_time` alone acts.
# `after` is the number of infections that must have occurred first.
struct ClockWindow
    start::Float64
    stop::Float64
    after::Int
end

# A schedule changes when the wrapped intervention acts, not how. The traits
# come from the wrapped intervention and the hook is forwarded.
time_aware(s::Scheduled) = time_aware(s.intervention)
resolves_under_capacity(s::Scheduled) = resolves_under_capacity(s.intervention)
discovers_actions(s::Scheduled) = discovers_actions(s.intervention)
has_competing_risk(::Scheduled) = true

# Computes `time_aware` from the trait of `intervention` once, rather than
# asking on every call a hook makes.
function Scheduled(
        intervention::AbstractIntervention, condition, start_time::Float64,
        can_lapse::Bool, triggers::Tuple, window = nothing
    )
    return Scheduled(
        intervention, condition, start_time, can_lapse, triggers,
        time_aware(intervention), window
    )
end

"""
    AbstractTrigger

Base type for a `start_after` trigger passed to [`Scheduled`](@ref), as in
`Scheduled(iv; start_after = ReportedCases(20))`. A subtype implements
[`is_triggered!`](@ref) to say whether its condition holds now, and may
override the trait [`trigger_can_lapse`](@ref) to say whether that can turn
false again. `Scheduled` reads `trigger_can_lapse` to set its own `can_lapse`
flag, so a trigger written outside the package works
without editing `Scheduled`.

A trigger that also implements the three-argument [`is_triggered!`](@ref)
can gate an admitted action by whom it is for rather than only by the
population as a whole, and one that implements [`opened_at`](@ref) can be
wrapped in [`After`](@ref) to open a fixed delay after its own condition
first held.
"""
abstract type AbstractTrigger end

"""
    is_triggered!(trigger, state::SimulationState) -> Bool
    is_triggered!(trigger, state::SimulationState, action) -> Bool

Whether `trigger`'s condition holds now. A trigger must keep no state of its
own between calls, because the same trigger object is reused across the
repeated simulations of `simulate(model, n)` (serially, or across threads
under `parallel = true`): derive what it needs from `state`, or keep working
values in `state.scratch`, which belongs to the run.

The simulation asks the gate about 1.7 times per individual, so a trigger that
walks the population on every call makes a run quadratic in the number of
individuals. Read a running total instead, as [`Infections`](@ref) reads
`cumulative_cases`.

The three-argument form is asked when `Scheduled` admits an
[`InterventionAction`](@ref EpiBranch.InterventionAction) (such as a dose),
with `action` the one proposed. Its default calls the two-argument form,
ignoring `action`, so an existing trigger keeps working unchanged. A trigger
that reads `action.individual`, for example a group attribute, gates that
action for the person it is for rather than the whole population at once.
"""
function is_triggered! end
# `state` and `action` are left untyped, rather than `state::SimulationState`,
# so that a trigger overriding the three-argument form as loosely as the
# built-in two-argument triggers already do (`is_triggered!(::T, state) = ...`)
# is unambiguously more specific than this default, not merely different from
# it on another argument.
is_triggered!(trigger::AbstractTrigger, state, action) = is_triggered!(trigger, state)

"""
    trigger_can_lapse(trigger) -> Bool

Whether `trigger`'s condition, once true, can turn false again. The
default is the conservative `true`: a trigger written outside the package
is assumed able to close again until it says otherwise, as an opaque
[`Scheduled`](@ref) predicate already is. [`Infections`](@ref) and
[`ReportedCases`](@ref) both return `false`, since neither `cumulative_cases`
nor the number of reports already due can fall.

Answer about the accepted timeline. Admitting a scheduled action asks the gate
with that action's own time in place of the simulation clock, which settles
whether that action is admitted rather than whether the window closes. The
distinction is worth the care: a schedule that can close speaks for none of
the isolation releases its intervention recorded; `true` where `false`
belongs costs a likelihood term rather than buying safety.
"""
trigger_can_lapse(::AbstractTrigger) = true

"""
    infection_threshold(trigger) -> Union{Nothing, Int}

The number of infections after which `trigger` is open when that is its only
condition, otherwise `nothing` (the default). [`Infections`](@ref) returns its `n`.
"""
infection_threshold(::AbstractTrigger) = nothing

"""
    required_transitions(trigger) -> Tuple
    required_transitions(intervention) -> Tuple

The transitions a trigger, or an intervention, needs the model's `progression`
to hold. Each entry is a transition type, or a pair such as `Testing => :pcr`
for the step of that type with that `name`. Default: `()`, nothing required.

A trigger reads `Individual.state`, and the keys it reads are written by the
progression: a model composed without the transition that writes them
leaves the gate shut for the whole run. [`ModelSpec`](@ref) asks this of every
`start_after` trigger and warns when the model does not hold what the trigger
names. [`ReportedCases`](@ref) names [`Reporting`](@ref).

An [`IsolationTrigger`](@ref) and an intervention answer the same way.
[`Isolation`](@ref) returns its trigger's answer plus `Testing` when its
`test_sensitivity` is a `Testing` step. For an intervention, a model without
the transition is an `ArgumentError` when the `ModelSpec` is built.

A key an attributes function supplies, such as `:onset_time` from
[`clinical_presentation`](@ref), cannot be named this way: declare it with
[`required_fields`](@ref EpiBranch.required_fields) instead.
"""
required_transitions(::AbstractTrigger) = ()
required_transitions(::AbstractIntervention) = ()

"""
    required_fields(trigger) -> Vector{Symbol}

The population characteristics a trigger reads from `Individual.state`, such
as `:onset_time` set by [`clinical_presentation`](@ref). Default: none.
[`Scheduled`](@ref) adds these to the fields its wrapped intervention already
requires, so [`ModelSpec`](@ref) catches a model missing them the same way it
catches an intervention missing a field of its own.
"""
required_fields(::AbstractTrigger) = Symbol[]

"""
    opened_at(trigger, state::SimulationState) -> Union{Nothing, Real}

The day on which `trigger` turned true, if it can name one, or `nothing`.
[`After`](@ref) reads this to start its delay from the moment a trigger
opened, rather than from whenever the gate next happens to be checked, which
can be well after the condition itself became true.

The default is `nothing`, the conservative answer for a trigger written
outside the package: most triggers need not implement this to work with
`Scheduled` directly, only to be wrapped in `After`. [`Infections`](@ref) and
[`ReportedCases`](@ref) both answer exactly, from the `n`-th infection or
report.
"""
opened_at(::AbstractTrigger, ::SimulationState) = nothing

"""
    Infections(n)

A `start_after` trigger for [`Scheduled`](@ref) that opens once there have
been `n` infections. Each infection counts as it happens, including one that is
never reported or is reported later. `Scheduled(iv; start_after = Infections(n))`
is the same as `Scheduled(iv; start_after_cases = n)`.
"""
struct Infections <: AbstractTrigger
    n::Int
end
is_triggered!(t::Infections, state::SimulationState) = state.cumulative_cases >= t.n
trigger_can_lapse(::Infections) = false
infection_threshold(t::Infections) = t.n

# Every infection time the population holds, counting a reinfected host's
# earlier episode as well as its current infection: mirrors `_report_log`,
# which the comment there explains in full. Cached in `state.scratch` once
# the `n`-th time is found, since it is settled for good from then on
# (`Infections` cannot lapse); read afresh on every call before that, which
# costs no more than a single `is_triggered!` already would once summed over
# the calls it takes to reach `n`. `state` is left unparametrised by the
# host's own number type, as `opened_at`'s default is, rather than written
# `state::SimulationState{T}) where {T}`: pinning only the first of
# `SimulationState`'s four parameters there leaves a method Julia cannot
# always tell is strictly narrower than the plain default on `state`,
# wrongly calling the two ambiguous.
function opened_at(t::Infections, state::SimulationState)
    then = _population_when_asked(state)
    then === nothing || then.cases >= t.n || return nothing
    cached = get(state.scratch, (t, :opened_at), nothing)
    T = typeof(state.max_infection_time)
    cached === nothing || return cached::T
    times = T[]
    for ind in individuals(state)
        for episode in ind.episodes
            push!(times, episode.infection_time)
        end
        is_infected(ind) && isfinite(ind.infection_time) && push!(times, ind.infection_time)
    end
    length(times) >= t.n || return nothing
    time = partialsort!(times, t.n)
    state.scratch[(t, :opened_at)] = time
    return time
end

# The reports dated by `state.max_infection_time`, counting every episode of a
# host infected more than once: a reinfection resets the live `:reported` flag
# and archives the episode holding it, and a report the health system has made
# stays made. Read from a log of the reports, so a call costs a binary search
# however large the run.
function _reported_cases_due(state::SimulationState)
    then = _population_when_asked(state)
    then === nothing ||
        return count(<=(state.max_infection_time), _report_times(state, then))
    return searchsortedlast(_confirmed_report_log(state).times, state.max_infection_time)
end

# The reports of the cases that had settled at `then`.
function _report_times(state, then::_Population)
    settled = filter(ind -> ind.infection_time <= then.time, individuals(state))
    return sort!(filter!(isfinite, [Float64(_report_time(ind.state)) for ind in settled]))
end

# The run's report log, created on first use and brought up to date. The time
# type is read from `state` because the callers leave it unparametrised.
function _confirmed_report_log(state::SimulationState)
    T = typeof(state.max_infection_time)
    log = get!(() -> _report_log(state), state.scratch, (:report_log,))
    _confirm_reports!(log::_ReportLog{T}, individuals(state))
    return log
end

"""
    ReportedCases(n)

A `start_after` trigger for [`Scheduled`](@ref) that opens once `n` cases
have been reported by the current day of the simulation. A case reported after
that day does not count yet, unlike in [`Infections`](@ref). The model's
`progression` needs a [`Reporting`](@ref) step to record the reports, except
when `n = 0`, which opens from the start.
"""
struct ReportedCases <: AbstractTrigger
    n::Int
end
is_triggered!(t::ReportedCases, state::SimulationState) = _reported_cases_due(state) >= t.n
# `n = 0` opens before any report exists, so nothing in the progression is
# needed for the gate to open.
required_transitions(t::ReportedCases) = t.n > 0 ? (Reporting,) : ()
# Reports already due stay due: a report written for an earlier episode is
# counted from the archive once the host is reinfected, and the accepted
# clock only rises.
trigger_can_lapse(::ReportedCases) = false
# The report log already holds every report in the order it falls due,
# `_reported_cases_due`'s own binary search included; the `n`-th report's own
# day, rather than a count against the current clock, is exactly when
# `ReportedCases(n)` opened. `state` is left unparametrised, as `Infections`'s
# own `opened_at` is, for the same reason given there.
function opened_at(t::ReportedCases, state::SimulationState)
    then = _population_when_asked(state)
    times = then === nothing ? _confirmed_report_log(state).times : _report_times(state, then)
    return length(times) >= t.n ? times[t.n] : nothing
end

"""
    After(trigger, delay)

A `start_after` trigger for [`Scheduled`](@ref) that opens `delay` days after
`trigger` itself opened, found through [`opened_at`](@ref) rather than from
whenever the combined gate is next checked, which can land well after
`trigger`'s own condition first held.

# Examples
```julia
# Isolation from seven days after the fifth reported case
Scheduled(iso; start_after = After(ReportedCases(5), 7.0))
```

`trigger` must itself answer [`opened_at`](@ref) with something other than
the conservative default `nothing`; [`Infections`](@ref) and
[`ReportedCases`](@ref) both do. Building an `After` around a trigger that
does not throws straight away, rather than leaving a gate that can silently
never open.
"""
struct After{T <: AbstractTrigger} <: AbstractTrigger
    trigger::T
    delay::Float64
    function After(trigger::T, delay::Real) where {T <: AbstractTrigger}
        _has_own_method(opened_at, T, AbstractTrigger) || throw(
            ArgumentError(
                "$(nameof(T)) does not implement `opened_at`, so `After` " *
                    "cannot tell when it opened"
            )
        )
        return new{T}(trigger, Float64(delay))
    end
end
function is_triggered!(a::After, state::SimulationState, action = nothing)
    t = opened_at(a.trigger, state)
    return t !== nothing && state.max_infection_time >= t + a.delay
end
trigger_can_lapse(a::After) = trigger_can_lapse(a.trigger)
required_transitions(a::After) = required_transitions(a.trigger)
required_fields(a::After) = required_fields(a.trigger)
function opened_at(a::After, state::SimulationState)
    t = opened_at(a.trigger, state)
    return t === nothing ? nothing : t + a.delay
end

# ── Keyword convenience constructor ──────────────────────────────────

function Scheduled(
        intervention::AbstractIntervention;
        start_time::Union{Float64, Nothing} = nothing,
        end_time::Union{Float64, Nothing} = nothing,
        start_after_cases::Union{Int, Nothing} = nothing,
        start_after::Union{AbstractTrigger, Nothing} = nothing
    )
    conditions = Function[]
    start_time !== nothing && push!(conditions, s -> s.max_infection_time >= start_time)
    end_time !== nothing && push!(conditions, s -> s.max_infection_time <= end_time)
    start_after_cases !== nothing &&
        push!(conditions, s -> s.cumulative_cases >= start_after_cases)

    isempty(conditions) && start_after === nothing &&
        error("Scheduled requires at least one condition")

    # `start_after` is checked separately, from `triggers` below, rather
    # than folded in here, so that `is_active` can offer it the action being
    # admitted; see `is_triggered!`.
    condition = if isempty(conditions)
        s -> true
    elseif length(conditions) == 1
        conditions[1]
    else
        s -> all(c -> c(s), conditions)
    end
    t = start_time === nothing ? 0.0 : start_time
    can_lapse = end_time !== nothing ||
        (start_after !== nothing && trigger_can_lapse(start_after))
    triggers = start_after === nothing ? () : (start_after,)
    after = start_after === nothing ? 0 : infection_threshold(start_after)
    window = if after === nothing
        nothing
    else
        ClockWindow(
            t, end_time === nothing ? Inf : end_time,
            max(after, something(start_after_cases, 0))
        )
    end
    return Scheduled(intervention, condition, t, can_lapse, triggers, window)
end

# Predicate constructor: no individual-level reset. The predicate is opaque, so
# it is assumed able to lapse.
function Scheduled(intervention::AbstractIntervention, condition)
    return Scheduled(intervention, condition, 0.0, true, ())
end

# ── Protocol delegation ──────────────────────────────────────────────

is_active(s::Scheduled, state::SimulationState) = is_active(s, state, nothing)

# `action`, when given, is the `InterventionAction` `Scheduled` is deciding
# whether to admit: each of `s.triggers` is then asked about it through the
# three-argument `is_triggered!`, so a trigger that reads the action's own
# individual can gate it rather than the whole population at once. With no
# action to offer, every trigger is asked its plain two-argument question
# instead of the three-argument one with `nothing` in its place; a trigger
# that implements only the action-aware form, expecting a real one, is then
# never called with something else.
function is_active(s::Scheduled, state::SimulationState, action)
    s.condition(state) || return false
    action === nothing && return all(t -> is_triggered!(t, state), s.triggers)
    return all(t -> is_triggered!(t, state, action), s.triggers)
end

# Whether `s`'s condition holds evaluated as of `t` rather than the clock the
# caller is otherwise running under. `state.max_infection_time` is moved
# there for the check and restored before returning, even if the condition
# throws, since each simulation owns its own state. A population-reading
# condition (a trigger, an opaque predicate) still sees the population as it
# stands right now, only the clock itself moves: the same approximation
# `apply_actions!` already makes for a proposed dose's own time.
function _active_at(s::Scheduled, t, state, action = nothing)
    previous_time = state.max_infection_time
    try
        state.max_infection_time = t
        return is_active(s, state, action)
    finally
        state.max_infection_time = previous_time
    end
end

# Whether a schedule around an intervention depends on more than the clock.
_counts_population(iv) = false
_counts_population(w::InterventionWrapper) = _counts_population(wrapped_intervention(w))
_counts_population(s::Scheduled) =
    s.window === nothing || s.window.after > 0 || _counts_population(s.intervention)

# Overrides the plain forwarding from `InterventionWrapper`: a trigger's own
# fields must be checked too, not only the wrapped intervention's.
function required_fields(s::Scheduled)
    return reduce(
        union, (required_fields(t) for t in s.triggers);
        init = required_fields(s.intervention)
    )
end

# `initialise_individual!` is inherited ungated from `InterventionWrapper`:
# fields must exist before the policy activates.

function resolve_individual!(s::Scheduled, ind, state)
    s.time_aware || is_active(s, state) || return nothing
    _admitting(s, state) do
        resolve_individual!(s.intervention, ind, state)
    end
    s.time_aware && _reset_unless_in_schedule!(s, ind, state)
    return nothing
end

function on_late_trace!(s::Scheduled, ind, state)
    s.time_aware || is_active(s, state) || return nothing
    s.time_aware || return on_late_trace!(s.intervention, ind, state)
    _late_trace_or_keep!(
        () -> _admitting(s, state) do
            on_late_trace!(s.intervention, ind, state)
        end,
        () -> _reset_unless_in_schedule!(s, ind, state), s, ind, state
    )
    return nothing
end

# Checks an effect the wrapped intervention proposes against the schedule as it
# is admitted, unless a wrapper outside is already admitting.
function _admitting(f, s::Scheduled, state)
    key = (:trace_admitter, _innermost(s))
    (s.time_aware && !haskey(state.scratch, key)) || return f()
    return _with_scratch(f, state, key, s)
end

# Undo the wrapped intervention's effect on `ind` unless it falls inside the
# schedule's window at its own time, exactly as `_action_in_schedule` checks a
# proposed action. An effect that never ran (`intervention_time` still at its
# default) has nothing to undo.
function _reset_unless_in_schedule!(s::Scheduled, ind::Individual, state)
    t = intervention_time(s.intervention, ind)
    isfinite(t) || return nothing
    _active_at(s, t, state) && return nothing
    flags = _number_of_flags(ind)
    reset!(s.intervention, ind)
    _traces_forward(s) && _void_traces!(state, ind, flags)
    return nothing
end

# A schedule that can close again must not let the wrapped intervention's own
# `infectious_removal_time` speak for it when the reported permanence only
# reflects a missing release: an isolation or quarantine with no `duration`
# reports a removal this way, but the gated per-contact risk already
# re-checks `is_active` at every proposal, exactly as it does for a finite
# `duration`. The window stays open, and the schedule's end decides instead.
# `binding_release` tells that kind of removal apart from one that is
# permanent on its own terms, with no releasable stretch behind it: isolation
# and quarantine declare it, a component that never records such a stretch
# does not, and its own answer stands. A schedule that cannot close again has
# nothing to hand the case back with either way and keeps the wrapped
# intervention's own answer.
function infectious_removal_time(s::Scheduled, ind::Individual)
    s.can_lapse && binding_release(s.intervention) && return Inf
    return infectious_removal_time(s.intervention, ind)
end

"""
    persistent_competing_risks(intervention) -> Bool

Whether protection already given (for example to a vaccinated person)
continues after a [`Scheduled`](@ref) campaign has stopped. The default is
`false`; vaccination returns `true`, and `Scheduled` and
[`CapacityConstrained`](@ref) answer for the intervention they contain.
`Scheduled` still controls who newly receives the intervention.

For extension authors: an intervention returning `true` must base its
[`competing_risk`](@ref EpiBranch.competing_risk) on the effects it has
recorded and their dates, returning `nothing` before any effect is recorded.
"""
persistent_competing_risks(::AbstractIntervention) = false
persistent_competing_risks(::AbstractVaccination) = true

"""
    may_lapse(intervention) -> Bool

Whether a block `intervention` has composed could later be lifted, so that a
continuous-time race must not treat it as certain for good however sure it
looks at one proposal. The default is `false`. A [`Scheduled`](@ref) answers
`true` unless the intervention it wraps declares
[`persistent_competing_risks`](@ref EpiBranch.persistent_competing_risks),
since protection derived from a recorded dose does not depend on the
clock of the schedule. A subtype of
[`InterventionWrapper`](@ref EpiBranch.InterventionWrapper) forwards the
answer of the intervention it wraps.

For extension authors: a wrapper that can lift a block the intervention it
wraps would keep, such as a seasonal closure, returns `true`. Without that, it
inherits [`standing_block`](@ref EpiBranch.standing_block) from what it wraps
and the race may stop proposing contacts for a pair although the block will
later lift.
"""
may_lapse(::AbstractIntervention) = false
function may_lapse(s::Scheduled)
    return persistent_competing_risks(s.intervention) ? may_lapse(s.intervention) : true
end

# A schedule that cannot close again honours the inner removal's releases for
# good, so its stretches can be read back; one with an end withdraws the block
# part-way through a stretch it recorded, which the record cannot express.
# Closing the window withdraws a block before the release it reported, so a
# schedule that can close speaks for none of the inner releases.
binding_release(s::Scheduled) = !s.can_lapse && binding_release(s.intervention)

function removal_gap_host_times(s::Scheduled)
    s.can_lapse && return ()
    return removal_gap_host_times(s.intervention)
end

function competing_risk(s::Scheduled, parent, contact, state)
    (persistent_competing_risks(s.intervention) || is_active(s, state)) || return nothing
    return competing_risk(s.intervention, parent, contact, state)
end

# Which contacts the ring grows from. A time-aware intervention has already
# had each target's own trace checked against the schedule, by
# `trace_contacts!`, which always runs first; a target whose trace did not
# stick is not `is_traced`, so the wrapped `keep_active` already excludes it
# without gating here on the stale infector-level clock. One that is not
# time-aware stays gated on the infector's clock, as every hook always was.
function keep_active(s::Scheduled, state, targets, is_new)
    s.time_aware || is_active(s, state) || return ()
    return keep_active(s.intervention, state, targets, is_new)
end

# Tracing: a time-aware intervention has each contact's own trace checked
# against the schedule at its own time, below, rather than at the
# infector's; one that is not stays gated on the infector's clock, as every
# hook always was.
function trace_contacts!(s::Scheduled, state, infector, contacts, not_before = nothing)
    s.time_aware || is_active(s, state) || return nothing
    if not_before === nothing
        trace_contacts!(s.intervention, state, infector, contacts)
    else
        trace_contacts!(s.intervention, state, infector, contacts, not_before)
    end
    if s.time_aware
        for c in contacts
            _reset_unless_in_schedule!(s, c, state)
        end
    end
    return nothing
end
