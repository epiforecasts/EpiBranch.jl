# ── Trait protocol for contact tracing ──────────────────────────────
#
# Contact tracing factors into four independent points of variation,
# each a dispatched seam. A user-defined subtype slots in via a single method.

"""
    TraceEligibility

Rule for which cases have their contacts traced, and from when. Built in:
[`OnSymptomOnset`](@ref), [`OnLabConfirmation`](@ref), [`OnIsolation`](@ref),
[`SymptomaticParent`](@ref) (the default), [`PreviouslyTraced`](@ref),
[`TraceEveryone`](@ref) and [`TraceNobody`](@ref). Combine them with `&`
(and), `|` (or) and `!` (not), for example
`OnSymptomOnset() | OnLabConfirmation()` to trace suspected or confirmed
cases.

To write a new rule, define a subtype and a method of
[`is_eligible`](@ref EpiBranch.is_eligible).
"""
abstract type TraceEligibility end

"""
    is_eligible(eligibility, infector, contact, state) -> Bool

Whether `contact` of the case `infector` is traced under this rule (`true` by
default).
"""
is_eligible(::TraceEligibility, infector, contact, state) = true

# ── Built-in eligibility policies ─────────────────────────────────
#
# Each built-in is an *atomic* predicate — it tests one thing about the
# infector. Compose them with the boolean operators `&`, `|`, `!` (see
# below): e.g. `OnSymptomOnset() & !OnIsolation()` for "symptomatic but
# not yet isolated". Keeping predicates atomic is what makes that
# composition read correctly.

"""Trace contacts of symptomatic cases (clinical suspicion), starting from
symptom onset, so tracing can begin before lab confirmation or without it.
See [`trigger_time`](@ref EpiBranch.trigger_time)."""
struct OnSymptomOnset <: TraceEligibility end
is_eligible(::OnSymptomOnset, infector, contact, state) = _develops_symptoms(infector)

"""Trace contacts of cases that tested positive (lab confirmation), starting
from the case's isolation."""
struct OnLabConfirmation <: TraceEligibility end
function is_eligible(::OnLabConfirmation, infector, contact, state)
    return get(infector.state, :test_positive, false)
end

"""Trace contacts of isolated cases, starting from isolation."""
struct OnIsolation <: TraceEligibility end
is_eligible(::OnIsolation, infector, contact, state) = is_isolated(infector)

"""Trace the contacts of every case, whatever its status, starting from the
case's isolation."""
struct TraceEveryone <: TraceEligibility end

"""Trace no contacts."""
struct TraceNobody <: TraceEligibility end
is_eligible(::TraceNobody, infector, contact, state) = false

"""Trace contacts only of cases that were themselves traced as someone
else's contact. Negate it to stop a traced contact who later becomes a case
from being interviewed again: `SymptomaticParent() & !PreviouslyTraced()`.
By default such a case is interviewed like any other, on every transmission
model."""
struct PreviouslyTraced <: TraceEligibility end
is_eligible(::PreviouslyTraced, infector, contact, state) = is_traced(infector)

"""Trace contacts of cases that are symptomatic and isolated, starting from
isolation. This is the default `eligibility` of [`ContactTracing`](@ref).
`OnSymptomOnset() & OnIsolation()` picks out the same cases but starts from
the later of onset and isolation, so for a case isolated before its own onset
the two trace from different times (see [`trigger_time`](@ref EpiBranch.trigger_time))."""
struct SymptomaticParent <: TraceEligibility end
function is_eligible(::SymptomaticParent, infector, contact, state)
    return _develops_symptoms(infector) && is_isolated(infector)
end

# ── Composition ────────────────────────────────────────────────────
#
# Policies form a boolean algebra over the infector predicate. The
# wrapper types below are normally built through the operators `&`, `|`,
# `!` rather than by name, so user code reads as ordinary boolean logic:
#
#     OnSymptomOnset() | OnLabConfirmation()    # suspected or confirmed
#     OnSymptomOnset() & !OnIsolation()         # symptomatic, not isolated

"""Trace if any of the listed conditions holds. Usually written `a | b`."""
struct AnyOf{T <: Tuple} <: TraceEligibility
    conditions::T
    AnyOf(conditions...) = new{typeof(conditions)}(conditions)
end

function is_eligible(e::AnyOf, infector, contact, state)
    for condition in e.conditions
        is_eligible(condition, infector, contact, state) && return true
    end
    return false
end

"""Trace only if all of the listed conditions hold. Usually written `a & b`."""
struct AllOf{T <: Tuple} <: TraceEligibility
    conditions::T
    AllOf(conditions...) = new{typeof(conditions)}(conditions)
end

function is_eligible(e::AllOf, infector, contact, state)
    for condition in e.conditions
        is_eligible(condition, infector, contact, state) || return false
    end
    return true
end

"""Trace only if none of the listed conditions holds. `!a` is the
shorthand for a single condition."""
struct NoneOf{T <: Tuple} <: TraceEligibility
    conditions::T
    NoneOf(conditions...) = new{typeof(conditions)}(conditions)
end

function is_eligible(e::NoneOf, infector, contact, state)
    for condition in e.conditions
        is_eligible(condition, infector, contact, state) && return false
    end
    return true
end

# Boolean operators on policies. These only *construct* the wrappers
# above; evaluation happens later in `is_eligible`.
Base.:|(a::TraceEligibility, b::TraceEligibility) = AnyOf(a, b)
Base.:&(a::TraceEligibility, b::TraceEligibility) = AllOf(a, b)
Base.:!(a::TraceEligibility) = NoneOf(a)

# ── Trigger time ────────────────────────────────────────────────────
#
# Combined rules in full (see the `trigger_time` docstring). Each wrapped condition is either
# not met, met at a time, or met with no time of its own (a negation that
# holds). A negation that does not hold is not met. A negated combinator is
# timed as its De Morgan form, so `!(a & b)` is timed as `!a | !b`, and `!!a`
# as `a`. `AllOf` is not met if any condition is not met; otherwise it is met
# at the latest time among its timed conditions, or with no time if none is
# timed. `AnyOf` is not met if no condition is met; if one of its met
# conditions has no time, so does the `AnyOf` (and inside an `AllOf` it sets
# no time); otherwise it is met at the earliest time among its met
# conditions. A policy met with no time starts at the default trigger time
# (isolation, as for `TraceEveryone`) or earlier if a timed branch is met
# earlier, so `OnSymptomOnset() | !OnIsolation()` traces a never-isolated case
# from onset. A `NaN` time from a wrapped condition counts as never met.
#
# Two met policies get the same time if one is rewritten into the other by De
# Morgan's laws, double negation, commutativity, associativity or
# distributing `&` over `|` outside a negation, and `TraceNobody() | p` is
# timed as `p`; the exception is a policy whose own time is `NaN`, which
# gives `Inf` once wrapped. Other logically equal policies can differ, since
# a rewrite that adds or removes an untimed negation, or `TraceEveryone()`
# (timed at isolation), changes which times count. With `S = OnSymptomOnset()`,
# `L = OnLabConfirmation()`, `I = OnIsolation()` and a case with onset at 4,
# isolated at 9 and never lab-confirmed:
#
# - distributing inside a negation: `!(L & (!I | !S))` triggers at 9 and
#   `!((L & !I) | (L & !S))` at 4;
# - absorption by an untimed branch: `!L | (!L & S)` triggers at 4, `!L` at 9;
# - a condition joined with its negation: `S & (I | !I)` triggers at 9, `S`
#   at 4;
# - joining `TraceEveryone()`: `S & TraceEveryone()` at 9 and `S` at 4;
#   `S | TraceEveryone()` at 4 and `TraceEveryone()` at 9;
# - `!TraceNobody()` behaves as `TraceEveryone()` only at the top level:
#   `S & !TraceNobody()` at 4 and `S & TraceEveryone()` at 9.
#
# The four-argument form checks each wrapped condition against the contact
# and times it with its four-argument method. The three-argument form times
# each with its three-argument method and checks it with `nothing` for the
# contact, so `trigger_time(p, ...)`, `trigger_time(!!p, ...)` and
# `trigger_time(AllOf(p), ...)` agree for any met `p` whose own time is not
# `NaN`.
"""
    trigger_time(eligibility, infector, contact, state) -> Float64
    trigger_time(eligibility, infector, state) -> Float64

The time (in days) from which contacts of the case `infector` are traced
under this eligibility rule; [`ContactTracing`](@ref) adds its
`delay` on top. By default this is the case's isolation
time, or `Inf` (never) if the isolation does not count as a detection (see
[`is_isolated`](@ref)). [`OnSymptomOnset`](@ref) uses the onset time instead,
so suspicion-based tracing starts at symptom onset rather than waiting for
isolation or confirmation.

Combined rules take their time from the conditions they combine. `a & b`
starts at the latest time among its conditions, so
`OnSymptomOnset() & !OnIsolation()` traces from onset; `a | b` starts at the
earliest time among the conditions that hold. A negation that holds, such as
`!OnIsolation()` for a case not yet isolated, has no time of its own: it does
not move the time of an `&`, and a rule with no timed condition starts at the
case's isolation time (or earlier if a timed branch of an `|` holds). A
combined rule that does not hold gives `Inf`.

Rules that are logically equal usually give the same time, but not always,
because untimed negations and `TraceEveryone()` (timed at isolation) can add
or remove times. For example, `S & TraceEveryone()` with `S = OnSymptomOnset()`
starts at isolation while `S` alone starts at onset.

For extension authors: a rule timed from another event of the case defines a
three-argument method; one timed from the contact defines a four-argument
method (the four-argument form falls back to the three-argument one).
`ContactTracing` calls the four-argument form, and only once
[`is_eligible`](@ref EpiBranch.is_eligible) holds. A single rule's
`trigger_time` does not itself check eligibility. A combined rule containing a
condition that reads the contact must be timed with the four-argument form.
"""
function trigger_time(::TraceEligibility, infector, state)
    # A quarantine recorded while the person was still a susceptible contact
    # can precede their infection. The trace of their case starts no earlier
    # than that infection.
    t = _recorded_isolation_time(infector)
    return is_infected(infector) ? max(t, infector.infection_time) : t
end
trigger_time(::OnSymptomOnset, infector, state) = onset_time(infector)
function trigger_time(e::Union{AnyOf, AllOf, NoneOf}, infector, state)
    return _combined_time(_WithoutContact(), e, infector, nothing, state)
end

function trigger_time(e::TraceEligibility, infector, contact, state)
    return trigger_time(e, infector, state)
end

function trigger_time(e::Union{AnyOf, AllOf, NoneOf}, infector, contact, state)
    return _combined_time(_WithContact(), e, infector, contact, state)
end

# Which `trigger_time` method times the policies inside a combinator: the
# form the combinator was called with, so that wrapping a policy does not
# change which of its methods is used.
struct _WithContact end
struct _WithoutContact end
function _single_time(::_WithContact, e, infector, contact, state)
    return trigger_time(e, infector, contact, state)
end
function _single_time(::_WithoutContact, e, infector, contact, state)
    return trigger_time(e, infector, state)
end

# What every node of a combinator is evaluated against. `never` is `Inf` in
# the infector's time type, so AD dual numbers pass through, and is computed
# once per evaluation.
struct _TimingContext{F, T, I, C, S}
    form::F
    never::T
    infector::I
    contact::C
    state::S
end

_never(::Individual{T}) where {T} = T(Inf)
_never(infector) = oftype(isolation_time(infector), Inf)

function _combined_time(form, e, infector, contact, state)
    cx = _TimingContext(form, _never(infector), infector, contact, state)
    t, untimed = _met_time(cx, e, false)
    untimed || return t
    default = _single_time(form, TraceEveryone(), infector, contact, state)
    return min(t, isnan(default) ? cx.never : default)
end

# How `condition`, or its negation if `negated`, is met, as
# `(time, untimed)`. `time` is the earliest time at which it is met through
# a timed branch, `Inf` if there is none. `untimed` is whether it also
# holds with no time of its own, as a negation that holds does. A
# condition that is not met gives `(Inf, false)`. Negations are pushed
# inwards by De Morgan's laws, so equal policies get equal times.
function _met_time(cx::_TimingContext, condition::TraceEligibility, negated::Bool)
    met = is_eligible(condition, cx.infector, cx.contact, cx.state)::Bool
    negated && return (cx.never, !met)
    met || return (cx.never, false)
    t = _single_time(cx.form, condition, cx.infector, cx.contact, cx.state)
    return (isnan(t) ? cx.never : t, false)
end

function _met_time(cx::_TimingContext, e::AnyOf, negated::Bool)
    return negated ? _all_met(cx, e.conditions, true) : _any_met(cx, e.conditions, false)
end

function _met_time(cx::_TimingContext, e::AllOf, negated::Bool)
    return negated ? _any_met(cx, e.conditions, true) : _all_met(cx, e.conditions, false)
end

# `NoneOf(a, b)` is `!a & !b`, and its negation is `a | b`.
function _met_time(cx::_TimingContext, e::NoneOf, negated::Bool)
    return negated ? _any_met(cx, e.conditions, false) : _all_met(cx, e.conditions, true)
end

# The reductions below walk the conditions tuple one element at a time, so
# each step is compiled for that condition's type and the times stay
# unboxed.

# Met through any condition: the earliest of their times, and untimed if
# any condition is.
_any_met(cx, conditions, negated) = _any_met(cx, conditions, negated, cx.never, false)
_any_met(cx, ::Tuple{}, negated, t, untimed) = (t, untimed)
function _any_met(cx, conditions::Tuple, negated, t, untimed)
    tc, uc = _met_time(cx, first(conditions), negated)
    return _any_met(cx, Base.tail(conditions), negated, min(t, tc), untimed | uc)
end

# Met when every condition is. A condition that holds with no time of its
# own sets no time, so the latest time among the others decides. If no
# condition is timed, the whole holds with no time of its own and keeps
# the earliest of their timed branches: `(a | !b) & !c` is met at `a`'s
# time through `a & !c`.
function _all_met(cx, conditions, negated)
    return _all_met(cx, conditions, negated, oftype(cx.never, -Inf), cx.never, false)
end
function _all_met(cx, ::Tuple{}, negated, latest, earliest, timed)
    return timed ? (latest, false) : (earliest, true)
end
function _all_met(cx, conditions::Tuple, negated, latest, earliest, timed)
    tc, uc = _met_time(cx, first(conditions), negated)
    rest = Base.tail(conditions)
    uc && return _all_met(cx, rest, negated, latest, min(earliest, tc), timed)
    return _all_met(cx, rest, negated, max(latest, tc), earliest, true)
end

"""
    TraceRate

Rule for whether an eligible contact is actually found by tracing. Built in:
[`ConstantRate`](@ref), a fixed probability per contact. To write a new rule,
define a subtype and a method of [`traces`](@ref EpiBranch.traces).
"""
abstract type TraceRate end

"""
    traces(rate, infector, contact, state, rng) -> Integer

The draw for whether this eligible contact is successfully traced (randomly,
using `rng`): zero when it is not and nonzero when it is. A `Bool` is accepted.
"""
traces(::TraceRate, infector, contact, state, rng) = false

# The draw behind a probability trace rule; extensions may overload it.
_draw_traced(rng, p) = _draw_below(rng, p)

"""Each eligible contact is traced with probability `p`, given as a number, a
`Distribution` or a function of `(rng, infector)`."""
struct ConstantRate{P} <: TraceRate
    p::P
end
traces(r::ConstantRate, infector, contact, state, rng) =
    _draw_traced(rng, sample_value(r.p, rng, infector))
traces(r::ConstantRate{<:Real}, infector, contact, state, rng) = _draw_traced(rng, r.p)

"""
    TraceAction

What happens to a contact once traced: [`Quarantine`](@ref),
[`FlagOnly`](@ref) or [`RecordOnly`](@ref). To write a new action, define a
subtype and a method of
[`apply_trace!`](@ref EpiBranch.apply_trace!). An action that needs to follow
a contact up later, such as a test some days after the trace, also defines
[`intervention_actions`](@ref EpiBranch.intervention_actions) and, to read
what the follow-up found once the contact's own infection is known,
[`on_infection_settled!`](@ref EpiBranch.on_infection_settled!);
[`ContactTracing`](@ref) forwards both to the action it holds.
"""
abstract type TraceAction end

removes_source(::TraceAction) = true

"""
    apply_trace!(action, contact, state, trace_time, rng)

Act on `contact`, traced at `trace_time` (days); changes `contact` in place.
"""
apply_trace!(::TraceAction, contact, state, trace_time, rng) = nothing

"""
    prevents_contact(action::TraceAction) -> Bool

Whether the removal this action records stops its person meeting the people
they would infect, so the contacts it blocks are dropped rather than recorded.
[`ContactTracing`](@ref) answers as its action does. Default `false`: an action
that removes nobody blocks no contact.
"""
prevents_contact(::TraceAction) = false

"""
    intervention_actions(action::TraceAction, state, candidates)

Further actions a `TraceAction` proposes for its traced contacts, besides
what [`apply_trace!`](@ref EpiBranch.apply_trace!) already did immediately,
put through the same schedule and capacity machinery as any other
[`InterventionAction`](@ref EpiBranch.InterventionAction): a test some days
after the trace, say. Default: `nothing`, no further actions.
[`ContactTracing`](@ref) forwards to this once per case, exactly as
[`intervention_actions`](@ref EpiBranch.intervention_actions) does for a
plain [`AbstractIntervention`](@ref).
"""
intervention_actions(::TraceAction, state, candidates) = nothing

"""
    on_infection_settled!(action::TraceAction, individual, state, rng)

Continuous-time models only: called once a traced contact's own infection
time is fixed, before its onset or clinical transitions are worked out from
it, exactly as [`on_infection_settled!`](@ref EpiBranch.on_infection_settled!)
is for a plain [`AbstractIntervention`](@ref). By then everything a trace
recorded on the contact, such as a scheduled follow-up's day, already stands:
a contact traced from its own infector always settles after being traced (see
[`trace_contacts!`](@ref EpiBranch.trace_contacts!)). One reached only
through a wider ring (`ContactTracing`'s `depth > 1`) can already be settled,
in which case this has already run for it and does not run again. Use it for
an action whose outcome depends on the contact's own infection, such as a
test result that can shorten a quarantine already recorded with
[`revise_removal!`](@ref EpiBranch.revise_removal!). Default: does nothing.
[`ContactTracing`](@ref) forwards to this.
"""
on_infection_settled!(::TraceAction, individual, state, rng) = nothing

# Every tracer acts through this rather than `apply_trace!` directly: an
# action that draws on a capacity (one with a `capacity_key`) is filed in
# the running count as soon as it has set its flag, so a tracer that is not
# itself under `CapacityConstrained`, such as `SourceTracing`, still counts
# against the budget a wrapped one shares, whatever the action's type.
function _apply_trace!(action::TraceAction, contact, state, trace_time, rng, owner::Symbol)
    handles_before = get(contact.state, :_removal_handle_counter, 0)::Int
    log = _trace_log(state)
    if log === nothing
        apply_trace!(action, contact, state, trace_time, rng)
    else
        flags_before = _number_of_flags(contact)
        log.own_action = true
        try
            apply_trace!(action, contact, state, trace_time, rng)
        finally
            log.own_action = false
        end
        owner === :contact && _log_flags!(log, contact, flags_before)
    end
    _note_owned_handles!(contact, owner, handles_before)
    key = capacity_key(action)
    key === nothing && return nothing
    _capacity_used(get(contact.state, key, nothing)) && _note_capacity_use!(state, key, contact)
    return nothing
end

# The key a quarantine records its own removals under, apart from the shared
# history `set_isolated!` keeps, so that its block covers its own days only.
const QUARANTINE_STRETCHES_KEY = :_quarantine_stretches
const _QUARANTINE_START_KEY = :_quarantine_start

"""
    Quarantine(; duration, post_quarantine_transmission = 0.0, prevents_contact = true)

Quarantine a traced contact from the time they are reached (or from their own
isolation, if that is earlier), so they cannot infect others while
quarantined, or infect fewer of them if `post_quarantine_transmission` is
above zero. A trace that never arrives (trace time `Inf`) marks the contact
as traced and quarantined without changing any isolation already in place.

`duration` (required) is how long the quarantine lasts, in days: a number, a
distribution or a function of the random number generator and the individual,
`(rng, ind) -> ...`, drawn once per trace. There is no default, because
policies differ on how long quarantine should last. `Inf` keeps the contact
quarantined until the end of their infectious period. A finite duration
matters for a contact who escapes the traced exposure and is infected later
through another route: that person transmits normally once the quarantine
ends.

`ind.state[:trace_time]` is already set by the time `duration` is called. A
rule phrased as an end day counted from exposure, such as "until 14 days after
exposure", can subtract the trace time from that day to get a duration. A rule
that ends quarantine at symptom onset can compare it against
[`onset_time`](@ref)`(ind)`. A contact traced more than once (ring propagation
keeping the widest budget any infector gave it, or more than one child
triggering `SourceTracing` on the same parent) keeps its *earliest* trace in
`:trace_time`. On a later trace, that stored time predates the one `duration`
is being called for, so a rule that subtracts it from a fixed end day will run
longer than intended.

`post_quarantine_transmission` is the fraction of normal transmission that
continues during quarantine, between 0 and 1 (default 0, perfect quarantine).
As with leaky [`Isolation`](@ref), the infectious period stays open.

`prevents_contact` (default `true`) says whether a quarantined person has no
contact with the people they would have infected, so the contacts the
quarantine blocks are left out of [`contacts`](@ref) and tracing does not reach
them. Set it to `false` where quarantined people keep meeting, such as
quarantine at home with the household. See
[`prevents_contact`](@ref EpiBranch.prevents_contact).
"""
struct Quarantine{D, P <: Real} <: TraceAction
    duration::D
    prevents_contact::Bool
    post_quarantine_transmission::P
end
Quarantine(duration) = Quarantine(duration, true, 0.0)
function Quarantine(;
        duration, post_quarantine_transmission::Real = 0.0,
        prevents_contact::Bool = true
    )
    0 <= post_quarantine_transmission <= 1 || throw(
        ArgumentError(
            "`post_quarantine_transmission` must be between 0 and 1, " *
                "got $post_quarantine_transmission"
        )
    )
    return Quarantine(duration, prevents_contact, float(post_quarantine_transmission))
end
prevents_contact(q::Quarantine) = q.prevents_contact

function apply_trace!(q::Quarantine, contact, state, trace_time, rng)
    _note_traced_elsewhere!(state, contact)
    contact.state[:traced] = true
    contact.state[:quarantined] = true
    # A trace with no arrival time quarantines nobody: an isolation at `Inf`
    # removes the contact from nothing while reporting it as isolated and
    # detected, and `min` would carry a `NaN` into a standing isolation and
    # from there into the case's infectious window. `!OnIsolation()` reaches a
    # contact this way, no earlier than an isolation its infector has not had.
    # Returning before the draw also leaves the stream where it was for a
    # trace that changes nothing.
    isfinite(trace_time) || return nothing
    release_time = trace_time + _removal_duration(
        q.duration, rng, contact, "`Quarantine`'s `duration`"
    )
    record_removal!(contact, trace_time, release_time; key = QUARANTINE_STRETCHES_KEY)
    # This trace's own entry, read back merged with whatever isolation already
    # stands where the two overlap or touch, and apart from it otherwise.
    # Quarantine is never itself a detection; where it overlaps an unrecorded
    # isolation that started earlier, the merged view keeps that status (see
    # `_refresh_isolation_span!`), without this call having to ask.
    handle = _set_isolated!(contact, trace_time; release_time)
    # Every trace this contact has ever been quarantined by, so a full reset
    # (see `_reset_traced!`) withdraws each one: a contact traced
    # more than once (ring propagation, or more than one child triggering
    # `SourceTracing` on the same parent) extends its quarantine with a fresh
    # entry each time rather than revising the first.
    handles = get(contact.state, :_quarantine_removal_handles, nothing)
    contact.state[:_quarantine_removal_handles] =
        handles === nothing ? [handle] : push!(copy(handles), handle)
    # The day the quarantine in force began, which is what a capacity is
    # charged on: `:trace_time` is the earliest trace, including ones a
    # capacity refused, and can predate every entry recorded.
    contact.state[_QUARANTINE_START_KEY] =
        min(_state_real(contact.state, _QUARANTINE_START_KEY, Inf), trace_time)
    # Filed here as well as by the built-in tracers (`_apply_trace!`), so a
    # tracer written outside the package, which calls this directly, still
    # counts the quarantine against the budget a wrapped tracer shares.
    _note_capacity_use!(state, capacity_key(q), contact)
    return nothing
end

"""
    FlagOnly(; follow_up = Inf, probability = 1.0, delay = 0.0)

Record the contact as traced without quarantining them: they keep
transmitting until they would be isolated as a case. If they develop
symptoms, [`Isolation`](@ref) then isolates them at whichever comes first,
their own self-reported isolation or `delay` days after the later of the trace
time and their symptom onset. An asymptomatic contact is never isolated this
way.

`follow_up` is the number of days after the trace for which the contact is
followed. A contact whose onset comes later is not isolated because of the
trace; the trace stays on record ([`is_traced`](@ref), `:trace_time`).

`probability` is the chance that a listed contact is followed at all, and
`delay` the days from onset to isolation. Each is a number, a `Distribution`
or a function `(rng, contact) -> value`, drawn once per trace. A contact who is
not followed stays on record as traced.
"""
struct FlagOnly{F <: Real, P, D} <: TraceAction
    follow_up::F
    probability::P
    delay::D
end
function FlagOnly(; follow_up::Real = Inf, probability = 1.0, delay = 0.0)
    follow_up >= 0 || throw(ArgumentError("`follow_up` must not be negative, got $follow_up."))
    return FlagOnly(follow_up, probability, delay)
end

_followed(p::Real, rng, contact) = p >= 1 || _draw_below(rng, p)
_followed(p, rng, contact) = _draw_below(rng, sample_value(p, rng, contact))

function apply_trace!(fo::FlagOnly, contact, state, trace_time, rng)
    _note_traced_elsewhere!(state, contact)
    contact.state[:traced] = true
    contact.state[:quarantined] = false
    is_asymptomatic(contact) && return nothing
    _followed(fo.probability, rng, contact) || return nothing
    delay = _removal_duration(fo.delay, rng, contact, "`FlagOnly`'s `delay`")
    # A continuous-time model traces a contact before the race has settled its
    # infection, so its onset is still unknown. Isolation holds the recorded
    # time back to the onset once it is known, and never isolates a contact
    # that has none, which makes the trace time alone safe to record here.
    # A contact reached by several infectors keeps its earliest trace.
    ind_onset = onset_time(contact)
    traced_iso = isnan(ind_onset) ? trace_time : max(ind_onset, trace_time)
    flag_for_isolation!(contact, traced_iso; until = trace_time + fo.follow_up, delay)
    return nothing
end
removes_source(::FlagOnly) = false

"""Mark the contact as traced and apply no quarantine or isolation flag."""
struct RecordOnly <: TraceAction end
removes_source(::RecordOnly) = false
function apply_trace!(::RecordOnly, contact, state, trace_time, rng)
    _note_traced_elsewhere!(state, contact)
    contact.state[:traced] = true
    contact.state[:quarantined] = false
    return nothing
end

# ── ContactTracing intervention ──────────────────────────────────────

# What `ContactTracing` and `SourceTracing` share: both read an `eligibility`,
# a `trace_rate`, a `delay` and an `action`, and write the
# same tracing state, so the methods that depend only on those are written once.
abstract type _Tracing <: AbstractIntervention end

_trace_rate(probability) = ConstantRate(probability)
_trace_rate(rate::TraceRate) = rate

"""
    ContactTracing(eligibility, probability, delay, action;
                   depth = 1)
    ContactTracing(; probability, delay, action,
                   eligibility = SymptomaticParent(), depth = 1)

Trace the contacts of cases, and quarantine (or just record) the contacts
found. Isolation applies to cases ([`Isolation`](@ref)); quarantine applies to
traced contacts who are not yet known cases.

# Arguments
- `eligibility`: which cases have their contacts traced and from when, for
  example [`OnSymptomOnset`](@ref) (clinical suspicion, from onset),
  [`OnLabConfirmation`](@ref), [`OnIsolation`](@ref), [`TraceEveryone`](@ref)
  or [`TraceNobody`](@ref). Combine with `&`, `|` and `!`. The keyword form
  defaults to [`SymptomaticParent`](@ref) (symptomatic and isolated).
- `probability`: share of an eligible case's contacts that tracing finds, given
  as a number, a `Distribution` or an `(rng, case) -> value` function, or a
  [`TraceRate`](@ref).
- `delay`: days from when tracing of the case starts (its
  isolation by default, onset for `OnSymptomOnset`) to each contact being
  reached, given as a number, a `Distribution` or an `(rng, case) -> value` function.
- `action` (required): what happens to a contact who is found,
  [`Quarantine`](@ref) for a given `duration` or [`FlagOnly`](@ref) to record
  the trace without quarantining. There is no default, because policies differ
  in whether and for how long traced contacts are quarantined.
- `depth`: how far tracing reaches: 1 (default) traces contacts, 2 also
  contacts of contacts, and so on. Must be at least 1.

# Examples
```julia
# Trace on symptoms, without waiting for confirmation; quarantine for 7 days
ContactTracing(OnSymptomOnset(), 0.8, Exponential(1.0), Quarantine(duration = 7.0))

# Wait for lab confirmation; quarantine for 14 days
ContactTracing(OnLabConfirmation(), 0.6, Exponential(2.0), Quarantine(duration = 14.0))

# Trace suspected or confirmed cases
ContactTracing(
    OnSymptomOnset() | OnLabConfirmation(), 0.7, Exponential(1.5), Quarantine(duration = 7.0)
)

# Keyword form with the default eligibility (symptomatic and isolated)
ContactTracing(
    probability = 0.7, delay = Exponential(1.0),
    action = Quarantine(duration = 7.0)
)
```

# Ring depth

With `depth = 2` the traced contacts of a case have their own contacts traced
in turn: the contacts of contacts that level-2 ring vaccination targets. Each
infected, eligible case starts a fresh ring of radius `depth`. The ring also
grows through members who are never infected, wherever the model can name a
member's contacts before it settles (see
[`EpiBranch.reads_settled_state`](@ref)); such a member infects nobody. On a
model whose contacts persist (a household or a network), tracing also reaches
a neighbour already infected earlier than the case doing the tracing, not only
the case's own, still-uninfected neighbours: quarantining that neighbour blocks
transmission it has not yet made, the way `SourceTracing` blocks an infector
found through its own case. A traced contact who later becomes an eligible
case starts its own ring like any other case; add `!PreviouslyTraced()` to the
eligibility to interview each case only once.

Pair with [`RingVaccination`](@ref) to vaccinate the whole ring:

```julia
[ContactTracing(OnSymptomOnset(), 0.8, Exponential(1.0), Quarantine(duration = 7.0); depth = 2),
 RingVaccination(leaky_efficacy = 0.9)]
```

# Requirements and output

Needs symptom onset and the asymptomatic flag from
[`clinical_presentation`](@ref), and, depending on the eligibility, isolation
or test results from [`Isolation`](@ref). Each contact records whether it was
traced and quarantined, and `trace_time`, the day it was reached, from which
interventions acting on traced contacts are timed.

# Custom eligibility

A new eligibility rule is a subtype of [`TraceEligibility`](@ref) with a
method of [`is_eligible`](@ref EpiBranch.is_eligible). Case characteristics
set by [`clinical_presentation`](@ref) or [`demographics`](@ref) are in
`infector.state`:

```julia
struct SymptomaticOver65 <: TraceEligibility end

function EpiBranch.is_eligible(::SymptomaticOver65, infector, contact, state)
    return !is_asymptomatic(infector) && get(infector.state, :age, 0) >= 65
end
```
"""
struct ContactTracing{
        E <: TraceEligibility, F <: TraceRate, D, A <: TraceAction,
    } <: _Tracing
    eligibility::E
    trace_rate::F
    delay::D
    action::A
    depth::Int

    # Every construction path ends here, so the ring radius is validated once
    # and `depth < 1` is rejected.
    function ContactTracing(
            eligibility::TraceEligibility, probability, delay,
            action::TraceAction;
            depth::Integer = 1
        )
        depth >= 1 ||
            throw(ArgumentError("ContactTracing depth must be at least 1, got $depth"))
        rate = _trace_rate(probability)
        return new{typeof(eligibility), typeof(rate), typeof(delay), typeof(action)}(
            eligibility, rate, delay, action, Int(depth)
        )
    end
end

function ContactTracing(;
        probability,
        delay,
        action::Union{TraceAction, Nothing} = nothing,
        eligibility::TraceEligibility = SymptomaticParent(),
        depth::Integer = 1
    )
    action === nothing &&
        throw(ArgumentError("ContactTracing requires `action`"))
    return ContactTracing(
        eligibility, probability, delay, action; depth
    )
end

required_fields(t::_Tracing) = required_fields(t.eligibility)
trait_components(t::_Tracing) = (t.action,)
# This is the time of the trace itself rather than the isolation time of the
# contact. A `FlagOnly` trace never writes an isolation, and a `Quarantine`
# trace can merge into an existing isolation that started at another time.
function intervention_time(t::_Tracing, ind::Individual)
    return _state_real(ind.state, _own_trace_time_key(_tracer_owner(t)), Inf)
end

# Required-field validation dispatches on the eligibility trait. Each
# atomic predicate declares only the state key it reads.
required_fields(::OnSymptomOnset) = [:asymptomatic, :onset_time]
required_fields(::OnLabConfirmation) = [:test_positive]
required_fields(::OnIsolation) = [:isolated]
required_fields(::SymptomaticParent) = [:asymptomatic, :isolated]
required_fields(::TraceEligibility) = Symbol[]  # Default for custom types

# Combinators inherit requirements from the policies they wrap.
function required_fields(e::Union{AnyOf, AllOf, NoneOf})
    return reduce(union, (required_fields(c) for c in e.conditions); init = Symbol[])
end

reset!(t::_Tracing, ind::Individual) = _reset_traced!(ind, _tracer_owner(t))

# `ContactTracing` (`:contact`) and `SourceTracing` (`:source`) write the same
# tracing state on whoever `apply_trace!` acts on. Each therefore keeps its own
# trace time and the removal handles of its own traces, as `Isolation` keeps
# `:_isolation_handle`. `reset!` undoes only the records of the calling tracer
# and leaves those of the other tracer, and any isolation recorded by another
# intervention, in place.
_own_trace_time_key(owner::Symbol) = owner === :contact ? :_contact_trace_time : :_source_trace_time
_own_handles_key(owner::Symbol) = owner === :contact ? :_contact_trace_handles : :_source_trace_handles
_other_tracer(owner::Symbol) = owner === :contact ? :source : :contact
_tracer_owner(::ContactTracing) = :contact

# Every removal entry `apply_trace!` just recorded on `contact`, whether a
# quarantine stretch or an isolation span, was numbered after `handles_before`.
# Those numbers belong to this tracer and it alone withdraws them.
function _note_owned_handles!(contact::Individual, owner::Symbol, handles_before::Int)
    handles_after = get(contact.state, :_removal_handle_counter, 0)::Int
    handles_after > handles_before || return nothing
    key = _own_handles_key(owner)
    new = collect((handles_before + 1):handles_after)
    owned = get(contact.state, key, nothing)
    contact.state[key] = owned === nothing ? new : vcat(owned, new)
    return nothing
end

# With a `log`, only what the owner itself set is withdrawn. A full reset also undoes
# what a tracer or an intervention written outside the package set.
function _reset_traced!(ind::Individual, owner::Symbol, log = nothing)
    other = _other_tracer(owner)
    other_traced = haskey(ind.state, _own_trace_time_key(other))
    _note_outside_time!(log, ind)
    elsewhere = log === nothing ? nothing : get(log.traced_elsewhere, ind.id, nothing)
    owned = Int[]
    claimed = Int[]
    for tracer in (owner, other)
        handles = get(ind.state, _own_handles_key(tracer), nothing)
        handles === nothing && continue
        append!(claimed, handles)
        tracer === owner && append!(owned, handles)
    end
    # A quarantine applied outside the tracers, for example by a custom tracer
    # through `apply_trace!`, is claimed by neither. Either tracer's reset
    # still undoes it, as a full reset always has.
    standing = get(ind.state, :_quarantine_removal_handles, nothing)
    standing === nothing || log !== nothing ||
        append!(owned, filter(h -> !(h in claimed), standing))
    entries = get(ind.state, :_removal_entries, nothing)
    if entries !== nothing && log === nothing
        for e in entries
            e[2] === QUARANTINE_STRETCHES_KEY && !(e[1] in claimed) && push!(owned, e[1])
        end
    end
    for handle in owned
        withdraw_removal!(ind, handle)
    end
    delete!(ind.state, _own_handles_key(owner))
    # `CapacityConstrained` counts the quarantine handles still standing, so
    # the handles withdrawn here must leave that count.
    if standing !== nothing
        kept = filter(h -> !(h in owned), standing)
        if isempty(kept)
            delete!(ind.state, :_quarantine_removal_handles)
            delete!(ind.state, _QUARANTINE_START_KEY)
        else
            ind.state[:_quarantine_removal_handles] = kept
            ind.state[_QUARANTINE_START_KEY] = minimum(
                e[3] for e in get(ind.state, :_removal_entries, ()) if e[1] in kept
            )
        end
    end
    delete!(ind.state, _own_trace_time_key(owner))
    # `:trace_time` is the earliest of the two tracers' own times.
    if other_traced
        ind.state[:trace_time] = _state_real(ind.state, _own_trace_time_key(other), Inf)
    else
        delete!(ind.state, :trace_time)
        # A `FlagOnly` trace writes this for both tracers alike. Without a log it can be
        # told apart only when the other tracer has not traced the individual.
        log === nothing && _clear_isolation_flag!(ind)
    end
    log === nothing || _withdraw_logged_flags!(log, ind)
    if elsewhere !== nothing && elsewhere < _state_real(ind.state, :trace_time, Inf)
        ind.state[:trace_time] = elsewhere
    end
    ind.state[:traced] = other_traced || elsewhere !== nothing
    ind.state[:quarantined] =
        (other_traced && !isempty(get(ind.state, _own_handles_key(other), ()))) ||
        (log !== nothing && !isempty(get(ind.state, :_quarantine_removal_handles, ())))
    if owner === :contact
        for k in (:traced_by, :trace_origin, :tracers, :trace_level, :_ring_remaining, :_ring_propagated)
            delete!(ind.state, k)
        end
    else
        delete!(ind.state, :source_traced_by)
    end
    return nothing
end

function initialise_individual!(::_Tracing, individual, state)
    get!(individual.state, :traced, false)
    get!(individual.state, :quarantined, false)
    return nothing
end

# Keep the earliest trace time across tracing systems, matching how
# `Quarantine` keeps the earliest isolation time: shared by `ContactTracing`
# and `SourceTracing`, whichever tracing system reaches a person first. A
# `NaN` says nothing about when they were reached, and `min` propagates it, so
# it would overwrite a good time another tracing system had already written; a
# custom `trigger_time` can return one.
function _record_trace_time!(ind::Individual, trace_time, owner::Union{Symbol, Nothing} = nothing)
    isnan(trace_time) && return nothing
    if owner !== nothing
        key = _own_trace_time_key(owner)
        ind.state[key] = min(_state_real(ind.state, key, Inf), trace_time)
    end
    ind.state[:trace_time] = min(_state_real(ind.state, :trace_time, Inf), trace_time)
    return nothing
end

# Record `tracer` among everyone whose trace reached `ind`, in `:tracers`,
# which `compute_trace_level!` searches for the nearest index case. `:traced_by`
# is the one of them that reached `ind` first, by the earliest `trace_time`
# and the first recorded on a tie, which makes reading a single tracer
# deterministic. `:trace_origin` is kept for the same trace as `:traced_by`.
# Called before `_record_trace_time!`, which overwrites the time it compares to.
function _record_tracer!(ind::Individual, tracer::Int, trace_time, origin::Int = tracer)
    tracers = get!(() -> Int[], ind.state, :tracers)::Vector{Int}
    tracer in tracers || push!(tracers, tracer)
    if !haskey(ind.state, :traced_by) ||
            trace_time < _state_real(ind.state, :trace_time, Inf)
        ind.state[:traced_by] = tracer
        ind.state[:trace_origin] = origin
    end
    return nothing
end

# The trace attempts for a single infector → contact pair, pushing an
# `InterventionAction` for each one that succeeds onto `actions` rather than
# acting immediately, so the batch collected over a whole `trace_contacts!`
# call can be admitted (and, under `CapacityConstrained`, rationed) together.
function _trace_pair!(
        ct::ContactTracing, state, infector, ind, rng, actions;
        ring::Bool = false, not_before = -Inf
    )
    # A contact enters the ring two ways. As a *seed*, when its infector is an
    # infected case meeting the eligibility condition (a symptomatic case,
    # say): this starts a fresh ring of radius `depth` around that case, timed
    # from the case's own trigger. By *propagation*, when its infector is
    # itself a traced ring member with budget left (`ring`): this is how the
    # ring reaches contacts-of-contacts, timed from when the ring reached that
    # member. A member that is both makes both attempts, as it does when its
    # contacts are known as soon as the ring reaches it, before it is
    # infected, and again once it is: whether a model can name a member's
    # contacts that early does not change how they are traced.
    #
    # Requiring the seed's infector to be infected stops an uninfected ring
    # member, which has its own clinical state, from re-seeding a fresh
    # full-radius ring and letting the fringe grow without bound. The ring
    # walk can also pass through an already-infected neighbour (see
    # `_walk_ring!` in sellke.jl); that walk marks the infector with
    # `_ring_hop`, so it is traced from as a ring member only, rather than
    # reseeding a second time.
    if ring && _first_ring_offer!(state, infector, ind)
        base = _ring_base(infector, state)
        remaining = get(infector.state, :_ring_remaining, 0)::Int - 1
        # The case that started the running walk, set by `_walk_ring!` on a
        # member it passes through; the root of the walk is its origin.
        origin = walk_origin(infector)
        _trace_attempt!(
            ct, state, infector, ind, rng, base, remaining, not_before, actions, origin; ring,
            asked = _first_asked(state, origin)
        )
    end
    base, asked = is_infected(infector) && !is_ring_hop(infector) ?
        _seed_time(ct.eligibility, infector, ind, state) : (nothing, nothing)
    if base !== nothing
        # A contact is offered again only when the trace would start earlier
        # than the one offered before.
        offered = get!(() -> Dict{Tuple{UInt, Int}, Real}(), infector.state, :_trace_offered)::Dict{Tuple{UInt, Int}, Real}
        key = (objectid(ct), ind.id)
        previous = get(offered, key, nothing)
        if previous === nothing || base < previous
            offered[key] = base
            _trace_attempt!(
                ct, state, infector, ind, rng, base, ct.depth - 1, not_before, actions,
                infector.id; asked
            )
        end
    end
    return nothing
end

# When the trace of contact `ind` of the case `infector` starts, or `nothing` if the rule
# does not hold, and the population at the time the rule was asked. A step can draw a contact
# after the case settled. It is traced as if it had been drawn before, under the records of
# the case kept by `_note_settled!`. For any other contact the rule reads the case as it is now.
function _seed_time(rule, infector, ind, state)
    log = _trace_log(state)
    late = log !== nothing && _from_scratch(state, _LATE_CONTACTS_KEY) === infector.id
    records = late ? get(log.asked, infector.id, nothing) : nothing
    records === nothing && return _start_under(rule, infector, ind, state), nothing
    now = infector.state
    start = asked = nothing
    try
        for record in records
            infector.state = record.case
            time = _start_under(rule, infector, ind, state)
            if time !== nothing && (start === nothing || time < start)
                start, asked = time, record.population
            end
        end
    finally
        infector.state = now
    end
    return start, asked
end
_start_under(rule, infector, ind, state) = is_eligible(rule, infector, ind, state) ?
    trigger_time(rule, infector, ind, state) : nothing

# Whether the answer of `rule` for a case can change after the case settles other than by
# its isolation, after which its contacts are traced again anyway.
_can_change(::TraceEligibility) = true
_can_change(
    ::Union{
        OnSymptomOnset, OnLabConfirmation, OnIsolation, TraceEveryone, TraceNobody,
        SymptomaticParent,
    }
) = false
_can_change(rule::Union{AnyOf, AllOf}) = any(_can_change, rule.conditions)

# Keep the record of a case as it settles, for a rule or a schedule whose answer can change.
# A case that stays infectious without end has contacts no run has drawn yet, and an
# uninterrupted run would have read more of them by now, so for its later contacts the rule
# reads the case as it is then.
function _note_settled!(state, ind, interventions, openings)
    log = _trace_log(state)
    log === nothing && return nothing
    isempty(openings) && return nothing
    opening = last(openings)
    opening.infector == ind.id && isfinite(opening.close_t) || return nothing
    changes(iv) = _traces_forward(iv) && (
        _can_change((_innermost(iv)::ContactTracing).eligibility) || _reads_population(iv)
    )
    any(changes, interventions) || return nothing
    log.asked[ind.id] = [_AskedRecord(_kept_record(ind), _population_now(state))]
    return nothing
end

# Keep it again when a trace has isolated the case and its contacts are traced again.
function _note_asked_again!(state, ind)
    log = _trace_log(state)
    log === nothing && return nothing
    records = get(log.asked, ind.id, nothing)
    records === nothing ||
        push!(records, _AskedRecord(_kept_record(ind), _population_now(state)))
    return nothing
end
_kept_record(ind) = _detach_removal_history!(copy(ind.state))

# A trace from a contact drawn after its infector settled has isolated the cases in `moved`,
# or isolated them earlier. An uninterrupted run draws that contact as the infector settles,
# and would have made the trace at `since`. A case that settles later is then isolated
# already.
function _note_known_isolations!(state, moved, since)
    log = _trace_log(state)
    log === nothing && return nothing
    for ind in moved
        ind.infection_time > since || continue
        log.known_isolations[ind.id] =
            min(get(log.known_isolations, ind.id, Inf), isolation_time(ind))
    end
    return nothing
end

# The end of the window of `case` as an uninterrupted run would have it when the case
# settled. `settled` is its end when it settled in this run. An isolation that leaves the
# window open does not end it.
function _close_when_settled(state, case, w, interventions, settled)
    log = _trace_log(state)
    log === nothing && return settled
    isolated = get(log.known_isolations, case.id, Inf)
    isolated < settled || return settled
    return _route_close(case, w, interventions) <= isolated ? oftype(settled, isolated) : settled
end
function _first_asked(state, id)
    log = _trace_log(state)
    records = log === nothing ? nothing : get(log.asked, id, nothing)
    return records === nothing ? nothing : first(records).population
end

# Whether a schedule refused a trace of `ind` at `time` when the rule was asked, but would
# let it through now, because the population has changed since. An uninterrupted run would
# not have made it.
function _refused_when_asked(ct, state, ind, from, time, asked)
    (asked === nothing || asked.cases == state.cumulative_cases) && return false
    log = _trace_log(state)
    (_rings_by_contact(log) && isfinite(time)) || return false
    i = findfirst(i -> _innermost(log.interventions[i]) === ct, log.current)
    i === nothing && return false
    iv = log.interventions[log.current[i]]
    _reads_population(iv) || return false
    action = _trace_action(ct, ind, time, from, nothing)
    return _in_schedules(iv, action, state) &&
        !_with_population(() -> _in_schedules(iv, action, state), state, asked)
end

# One attempt to trace `ind` from `infector`, the trace delay running from
# `base`, leaving the ring `remaining` hops to grow from `ind`. Who was
# reached, and from when, is recorded immediately — ring growth and later
# eligibility checks read it before any action is admitted — and only the
# action that follows up the contact (`apply_trace!`, a quarantine's removal
# or a flag) is queued, so `CapacityConstrained` can still turn it down.
function _trace_attempt!(
        ct::ContactTracing, state, infector, ind, rng, base, remaining, not_before, actions,
        origin; ring::Bool = false, asked = nothing
    )
    trace_rng = stream(rng, (infector.id, ind.id), :traced)
    hit = !iszero(traces(ct.trace_rate, infector, ind, state, trace_rng))
    trace_delay = hit ? _sample_time(
            ct.delay, stream(rng, (infector.id, ind.id), :trace_delay), infector
        ) : nothing
    log = _trace_log(state)
    # A contact cannot be sought before it exists, such as a funeral contact
    # before the funeral, so the delay runs from whichever comes later.
    trace_time = hit ? max(base, not_before) + trace_delay : nothing
    hit && log !== nothing && (trace_time = max(trace_time, log.earliest))
    if hit && _refused_when_asked(ct, state, ind, infector.id, trace_time, asked)
        hit, trace_time = false, nothing
    end
    record = _log_trace!(
        state, ct, infector, ind, trace_time, remaining, not_before, origin, ring
    )
    hit && _record_trace!(
        ct, state, ind, infector.id, trace_time, remaining, actions, origin, record
    )
    return nothing
end

# Record a trace that succeeded, and queue the action that follows it up.
function _record_trace!(
        ct::ContactTracing, state, ind, from, trace_time, remaining, actions, origin, record
    )
    _note_trace!(ct, state, ind, from, trace_time, origin, remaining)
    if isfinite(trace_time)
        action = _trace_action(ct, ind, trace_time, from, record)
        record === nothing || _note_admission!(record, state, action)
        push!(actions, action)
    else
        # A trace with no arrival time (`Inf`) follows nobody up, so it is
        # applied directly rather than queued: `InterventionAction` admission
        # always skips a non-finite time (see `admit_actions!`), and this
        # contact is traced, not scheduled or rationed, as `Quarantine`'s own
        # docstring says.
        _run_trace!(ct, ind, state, trace_time, from, record)
    end
    return nothing
end

# Write down who reached `ind` and when. It precedes the action, so that an action
# reading the contact's own state, such as a `Quarantine` `duration` function, can see
# it. Interventions that act on a traced contact time themselves from this, which is the
# same whatever the trace action and the contact's own clinical course.
function _note_trace!(ct::ContactTracing, state, ind, from, trace_time, origin, remaining)
    _record_tracer!(ind, from, trace_time, origin)
    _note_outside_time!(_trace_log(state), ind)
    _record_trace_time!(ind, trace_time, :contact)
    ind.state[:traced] = true

    # Record how far the ring can still grow from this contact, so a
    # contact-of-contact one hop further out can time its own trace from
    # here. Only `depth > 1` rings expand. A node several cases reach keeps
    # the widest budget any of them gave it.
    ct.depth > 1 && (
        ind.state[:_ring_remaining] = max(
            get(ind.state, :_ring_remaining, 0)::Int, remaining
        )
    )
    return nothing
end

# One attempt to trace a person from `from`, with what its action did, so that the trace
# can be put back as it was.
mutable struct _TraceRecord{C <: ContactTracing}
    const tracer::C
    # The tracer with its wrappers, as a position in the `interventions` of the log.
    const via::Int
    const from::Int
    const ring::Bool
    const not_before::Real
    const trace_time::Real
    const remaining::Int
    const origin::Int
    # Whether the trace succeeded, and was not voided by a schedule.
    hit::Bool
    # Whether the action ran, when, and whether it was the one that took up capacity
    # rather than one that followed on a person already counted.
    applied::Bool
    at::Real
    opened::Bool
    # Whether the schedules around the tracer let the action through, and whether its
    # person already used the capacity it would take up.
    in_schedule::Bool
    counted::Bool
    # The action with its draws made, and the generator as it found it when a function
    # made one of them, whose value can depend on the person's state.
    action::TraceAction
    rng::Union{Nothing, AbstractRNG}
    # The place held under a `HeldCapacity`.
    stay::Any
end
Base.copy(r::_TraceRecord) = _TraceRecord(
    r.tracer, r.via, r.from, r.ring, r.not_before, r.trace_time, r.remaining, r.origin,
    r.hit, r.applied, r.at, r.opened, r.in_schedule, r.counted, r.action, r.rng, r.stay
)

# Whether a trace by this action can be withdrawn, and its action run again. An action
# written outside the package can have set state of its own, which would stay.
_can_withdraw(::TraceAction) = false
_can_withdraw(::Union{Quarantine, FlagOnly, RecordOnly}) = true
_traces_must_stay(records) = any(r -> r.hit && !_can_withdraw(r.tracer.action), records)

# Whether an action draws random numbers when it runs.
_draws(::TraceAction) = true
_draws(q::Quarantine) = !(q.duration isa Real)
_draws(fo::FlagOnly) = !(fo.probability isa Real && fo.probability >= 1 && fo.delay isa Real)
_draws(::RecordOnly) = false

# `action` for `person` traced `at`, with every draw from a distribution made, in the
# order `apply_trace!` makes them. One that has nothing to draw has no draws left either.
_drawn(action::TraceAction, rng, person, at) = action
function _drawn(q::Quarantine{<:Distribution}, rng, person, at)
    duration = isfinite(at) ?
        _removal_duration(q.duration, rng, person, "`Quarantine`'s `duration`") : 0.0
    return Quarantine(duration, q.prevents_contact, q.post_quarantine_transmission)
end
function _drawn(
        fo::FlagOnly{F, P, D}, rng, person, at
    ) where {F, P <: Union{Real, Distribution}, D <: Union{Real, Distribution}}
    _draws(fo) || return fo
    # A contact who is not followed is on record as traced, and no more.
    is_asymptomatic(person) && return RecordOnly()
    _followed(fo.probability, rng, person) || return RecordOnly()
    delay = _removal_duration(fo.delay, rng, person, "`FlagOnly`'s `delay`")
    return FlagOnly(fo.follow_up, 1.0, delay)
end
# The default generator belongs to the task, and `deepcopy` returns it unchanged.
_saved(rng::Random.TaskLocalRNG) = copy(rng)
_saved(rng) = deepcopy(rng)

# The population when a tracing rule was asked about a case: how many cases had settled, the
# generation of the last one and its infection time.
struct _Population
    cases::Int
    generation::Int
    time::Float64
end
const _POPULATION_KEY = :_population_when_asked
_population_when_asked(state) =
    get(state.scratch, _POPULATION_KEY, nothing)::Union{_Population, Nothing}
_population_now(state) = _Population(
    state.cumulative_cases, state.current_generation, Float64(state.max_infection_time)
)

# Run `f` with the counts of the population as they were at `then`.
function _with_population(f, state, then::_Population)
    cases, generation = state.cumulative_cases, state.current_generation
    state.cumulative_cases, state.current_generation = then.cases, then.generation
    try
        return _with_scratch(f, state, _POPULATION_KEY, then)
    finally
        state.cumulative_cases, state.current_generation = cases, generation
    end
end

# A case and the population when a tracing rule was asked about the case.
struct _AskedRecord
    case::IndividualState
    population::_Population
end

# The attempts to trace each person, kept only by a run that may later discard
# contacts (see `_discard_contacts_after!`), and the interventions that made them.
mutable struct _TraceLog
    const interventions::Vector{AbstractIntervention}
    # The positions in `interventions` of those of the model now running.
    const current::Vector{Int}
    const records::Dict{Int, Vector{_TraceRecord}}
    # The (member, contact) pairs already offered to a ring.
    const ring_offers::Set{Tuple{Int, Int}}
    # For a (root, contact) pair, the members of the ring of `root` that have the contact,
    # when there are several: the one it was offered from, then those passed over.
    const ring_sources::Dict{Tuple{Int, Int}, Vector{Int}}
    # Which isolation flags `ContactTracing` set, as (person, position in their flags).
    const flags::Set{Tuple{Int, Int}}
    # The records of each case when its contacts were traced, as it settled and after each
    # trace that isolated it, if the answer of a tracing rule or a schedule can change.
    const asked::Dict{Int, Vector{_AskedRecord}}
    # The earliest isolation of each case that an uninterrupted run would have known when the
    # case settled, where the contact behind it was only drawn later.
    const known_isolations::Dict{Int, Float64}
    # The people a tracer written outside the package has traced, with the earliest
    # `:trace_time` it wrote, or `Inf` for none.
    const traced_elsewhere::Dict{Int, Real}
    # Whether the trace action now running is that of a built-in tracer.
    own_action::Bool
    # When the run was paused for the last step, or the first of several in a row. `NaN`
    # before any step. The contacts a step places reach tracing one at a time.
    paused_at::Float64
    # The earliest time a trace may arrive, set while a step offers pairs again.
    earliest::Float64
    # Whether a schedule has withdrawn traces since a step last offered a pair again.
    withdrawn::Bool
    # Whether the state has run under an intervention that acts on contacts in a way a
    # step cannot withdraw.
    lasting::Bool
    # What can protect a person in each model the run has had since `paused_at`.
    const protections::Vector{Tuple}
end
# The interventions, the generators and the records of cases are never changed in
# place, so copies share them.
Base.deepcopy_internal(log::_TraceLog, ::IdDict) = _TraceLog(
    copy(log.interventions), copy(log.current),
    Dict(id => copy.(r) for (id, r) in log.records),
    copy(log.ring_offers), Dict(k => copy(v) for (k, v) in log.ring_sources), copy(log.flags),
    Dict(id => copy(r) for (id, r) in log.asked), copy(log.known_isolations),
    copy(log.traced_elsewhere), log.own_action,
    log.paused_at, log.earliest, log.withdrawn, log.lasting,
    copy(log.protections)
)
# Whether person `id` was protected from case `from` at the last pause before a step, by
# every model since. The contacts of the pair drawn before that pause then stand.
_protected_throughout(log::_TraceLog, from, id, state) =
    all(p -> _protected_from(p, from, id, state) <= log.paused_at, log.protections)
_rings_by_contact(::Nothing) = false
_rings_by_contact(log::_TraceLog) = !isnan(log.paused_at)
const _TRACE_LOG_KEY = :_trace_log
# Set to the record of a trace while it is made again.
const _TRACE_REPLAY_KEY = :_trace_replay
# Set to a case while contacts drawn after it settled are traced.
const _LATE_CONTACTS_KEY = :_late_contacts_of
_from_scratch(state, key) =
    hasproperty(state, :scratch) ? get(state.scratch, key, nothing) : nothing
_trace_log(state) = _from_scratch(state, _TRACE_LOG_KEY)::Union{_TraceLog, Nothing}
_start_trace_log!(state) = get!(
    () -> _TraceLog(
        AbstractIntervention[], Int[], Dict{Int, Vector{_TraceRecord}}(),
        Set{Tuple{Int, Int}}(), Dict{Tuple{Int, Int}, Vector{Int}}(),
        Set{Tuple{Int, Int}}(), Dict{Int, Vector{_AskedRecord}}(),
        Dict{Int, Float64}(), Dict{Int, Real}(), false, NaN, -Inf, false, false, Tuple[]
    ),
    state.scratch, _TRACE_LOG_KEY
)::_TraceLog

_number_of_flags(ind) = (flags = _isolation_flags(ind); flags === nothing ? 0 : length(flags))

# Note the flags the action of a `ContactTracing` trace has just added.
function _log_flags!(log::_TraceLog, ind, before)
    foreach(i -> push!(log.flags, (ind.id, i)), (before + 1):_number_of_flags(ind))
    return nothing
end

# Withdraw the flags `ContactTracing` set on `ind`, and leave those of any other source.
function _withdraw_logged_flags!(log::_TraceLog, ind)
    flags = _isolation_flags(ind)
    flags === nothing && return nothing
    rest = [flag for (i, flag) in pairs(flags) if (ind.id, i) ∉ log.flags]
    length(rest) == length(flags) && return nothing
    foreach(i -> delete!(log.flags, (ind.id, i)), eachindex(flags))
    _clear_isolation_flag!(ind)
    foreach(((time, until, delay),) -> flag_for_isolation!(ind, time; until, delay), rest)
    return nothing
end

# A tracer written outside the package calls `apply_trace!` itself.
function _note_traced_elsewhere!(state, ind)
    log = _trace_log(state)
    log === nothing || log.own_action || get!(log.traced_elsewhere, ind.id, Inf)
    return nothing
end

# Such a tracer writes `:trace_time` itself. A time earlier than those of both built-in
# tracers is its own, and an earlier trace by one of them would overwrite it.
_note_outside_time!(::Nothing, ind) = nothing
function _note_outside_time!(log::_TraceLog, ind)
    time = _state_real(ind.state, :trace_time, Inf)
    own = min(
        _state_real(ind.state, _own_trace_time_key(:contact), Inf),
        _state_real(ind.state, _own_trace_time_key(:source), Inf)
    )
    time < own || return nothing
    log.traced_elsewhere[ind.id] = min(get(log.traced_elsewhere, ind.id, Inf), time)
    return nothing
end

# Withdraw every `ContactTracing` trace of `ind`, with the place held for a quarantine
# that no longer stands.
function _withdraw_contact_traces!(state, ind)
    log = _trace_log(state)
    _reset_traced!(ind, :contact, log)
    for iv in log.interventions
        key = capacity_key((_innermost(iv)::ContactTracing).action)
        (key === nothing || _capacity_used(get(ind.state, key, nothing))) && continue
        stays = _from_scratch(state, (:held_capacity, key))
        stays === nothing || delete!(stays, ind.id)
    end
    return nothing
end

# Whether a schedule has to check the traces just made. One made again passed when it was
# first made, and the condition can have lapsed since.
_checks_traces(state) = _from_scratch(state, _TRACE_REPLAY_KEY) === nothing

# A schedule withdrew every trace of `ind`, so the attempts count as failed. It also
# cleared the `flags` they had, unless another tracer has traced them.
function _void_traces!(state, ind, flags)
    log = _trace_log(state)
    log === nothing && return nothing
    _number_of_flags(ind) == 0 && foreach(i -> delete!(log.flags, (ind.id, i)), 1:flags)
    foreach(r -> r.hit = false, get(log.records, ind.id, ()))
    # It withdrew what a tracer written outside the package set as well.
    delete!(log.traced_elsewhere, ind.id)
    log.withdrawn = true
    return nothing
end

_traces_forward(iv) = traces_contacts(iv) && _innermost(iv) isa ContactTracing

# Whether `iv` acts on contacts in a way that a step cannot withdraw for one it discards.
function _acts_for_good(iv)
    _reads_contacts(iv) || return false
    tracer = _innermost(iv)
    # It acts on the infector of a case, whom a step never discards.
    tracer isa SourceTracing && return false
    return !(traces_contacts(iv) && tracer isa ContactTracing && _can_withdraw(tracer.action))
end

# Remember the interventions of a run, wrappers included. The model can change at a
# pause, and a trace made before is made again under those it was made under.
function _note_tracers!(state, interventions)
    log = _trace_log(state)
    log === nothing && return nothing
    log.lasting |= any(_acts_for_good, interventions)
    empty!(log.current)
    for iv in interventions
        _traces_forward(iv) || continue
        i = findfirst(o -> o === iv, log.interventions)
        i === nothing && (push!(log.interventions, iv); i = length(log.interventions))
        push!(log.current, i)
    end
    return nothing
end

# Log an attempt, and return its record.
function _log_trace!(
        state, ct, infector, ind, trace_time, remaining, not_before, origin, ring
    )
    log = _trace_log(state)
    log === nothing && return nothing
    i = findfirst(i -> _innermost(log.interventions[i]) === ct, log.current)
    record = _TraceRecord(
        ct, i === nothing ? 0 : log.current[i], infector.id, ring, not_before,
        something(trace_time, Inf), remaining, origin, trace_time !== nothing, false, Inf,
        false, true, false, ct.action, nothing, nothing
    )
    push!(get!(() -> _TraceRecord[], log.records, ind.id), record)
    return record
end

# A ring grows past a member in one batch (`:_ring_propagated`), until a step places
# contacts one at a time. Each contact of the member is then offered to the ring once.
function _first_ring_offer!(state, member, ind)
    log = _trace_log(state)
    log === nothing && return true
    _rings_by_contact(log) && (member.id, ind.id) in log.ring_offers && return false
    push!(log.ring_offers, (member.id, ind.id))
    return true
end

# Note that the ring of `root` passed over `contact` from `member`, having reached them
# from `first`.
function _note_passed_over!(log::_TraceLog, root, contact, first, member)
    sources = get!(() -> [first], log.ring_sources, (root, contact))
    member in sources || push!(sources, member)
    return nothing
end

# Allow the attempt in record `r` on person `id` to be made again.
function _forget_offer!(state, r::_TraceRecord, id)
    source = individuals(state)[r.from]
    if r.ring
        delete!(_trace_log(state).ring_offers, (r.from, id))
    else
        offered = get(source.state, :_trace_offered, nothing)
        offered === nothing || delete!(offered, (objectid(r.tracer), id))
    end
    return nothing
end

# Withdraw the traces of `ind`, and put back every successful attempt in `records` that
# took up the capacity its person uses, with what it did and the place it held.
function _reinstate_traces!(state, ind, records)
    quarantined = is_quarantined(ind)
    _withdraw_contact_traces!(state, ind)
    for r in records
        r.hit && r.applied && r.opened || continue
        _note_trace!(r.tracer, state, ind, r.from, r.trace_time, r.origin, r.remaining)
        r.stay === nothing ||
            (_held_stays(state, capacity_key(r.tracer.action))[ind.id] = r.stay)
        _run_trace!(r.tracer, ind, state, r.at, r.from, r)
    end
    # A `FlagOnly` or `RecordOnly` trace clears the mark. Another quarantine can have set
    # it again since, and still stand.
    quarantined && !isempty(get(ind.state, :_quarantine_removal_handles, ())) &&
        (ind.state[:quarantined] = true)
    return nothing
end

# Write down what decides whether `action` is admitted, apart from the capacity left.
function _note_admission!(record, state, action)
    # Made again, it has passed its schedules.
    if _checks_traces(state) && record.via != 0
        record.in_schedule =
            _in_schedules(_trace_log(state).interventions[record.via], action, state)
    end
    key = capacity_key(record.tracer.action)
    record.counted =
        key !== nothing && _capacity_used(get(action.individual.state, key, nothing))
    return nothing
end

# A trace outside its schedule stands only beside one within a schedule. Count it as
# failed when none is left.
function _drop_lapsed!(records)
    any(r -> r.hit && r.in_schedule, records) || foreach(r -> r.hit = false, records)
    return nothing
end

# Make the other successful attempts in `records` again, now that the trace that took up
# the capacity is withdrawn. One whose action ran, or was passed over for a person already
# counted, asks for capacity again. One the capacity refused stays refused. The wrappers
# passed the contact on when the trace was first made, and are not asked again.
function _ask_again!(state, ind, records)
    log = _trace_log(state)
    for r in filter(r -> r.hit && !(r.applied && r.opened), records)
        if r.in_schedule && (r.applied || r.counted)
            r.applied = false
            admitter = r.via == 0 ? r.tracer : _trace_admitter(log.interventions[r.via])
            actions = InterventionAction[]
            _with_scratch(state, _TRACE_REPLAY_KEY, r) do
                _record_trace!(
                    r.tracer, state, ind, r.from, r.trace_time, r.remaining, actions,
                    r.origin, r
                )
                admit_actions!(admitter, state, actions)
            end
        else
            _note_trace!(r.tracer, state, ind, r.from, r.trace_time, r.origin, r.remaining)
        end
    end
    return nothing
end

# Without a recorded trace time the isolation time of the member stands in,
# capped at its infection time as in `trigger_time`. A quarantine from before the
# infection therefore cannot start ring growth.
_ring_base(member, state) =
    _state_real(member.state, :trace_time, trigger_time(TraceEveryone(), member, state))

# The `InterventionAction` that follows up `ind` at `trace_time`, exactly as
# `apply_trace!` always has, so `Scheduled` and `CapacityConstrained` can
# admit it the same way they admit a dose.
function _trace_action(ct::ContactTracing, ind, trace_time, tracer_id, record)
    effect! = (person, at, state) -> _run_trace!(ct, person, state, at, tracer_id, record)
    return InterventionAction(ind, trace_time, effect!)
end
function _trace_action(t::_Tracing, ind, trace_time, tracer_id)
    owner = _tracer_owner(t)
    effect! = (person, at, state) -> _apply_trace!(
        t.action, person, state, at,
        stream(state.rng, (tracer_id, person.id), (:trace_action, owner)), owner
    )
    return InterventionAction(ind, trace_time, effect!)
end

# Run the action of a trace, and write what it did in its `record`. An action run before
# runs with the draws it had then.
function _run_trace!(ct::ContactTracing, person, state, at, from, record)
    if record === nothing
        rng = stream(state.rng, (from, person.id), (:trace_action, :contact))
        return _apply_trace!(ct.action, person, state, at, rng, :contact)
    end
    if record.rng === nothing
        rng = stream(state.rng, (from, person.id), (:trace_action, :contact))
        record.action = _drawn(record.action, rng, person, at)
        _can_withdraw(record.action) && _draws(record.action) && (record.rng = _saved(rng))
    else
        rng = _saved(record.rng)
    end
    key = capacity_key(ct.action)
    record.opened = key === nothing || !_capacity_used(get(person.state, key, nothing))
    _apply_trace!(record.action, person, state, at, rng, :contact)
    record.applied = true
    record.at = at
    stays = key === nothing ? nothing : _from_scratch(state, (:held_capacity, key))
    record.stay = stays === nothing ? nothing : get(stays, person.id, nothing)
    return nothing
end

traces_contacts(::ContactTracing) = true

"""Trace the contacts of `infector`, applying the same eligibility,
probability, delay and action to each pair. Each contact is traced no earlier
than its `not_before` time when one is given. Called once per case."""
function trace_contacts!(
        ct::ContactTracing, state, infector, contacts, not_before = nothing
    )
    rng = state.rng
    # A ring grows past a member once. The first batch that reaches it spends
    # its budget on its contacts; a later one would trace the same pairs again,
    # which is a second attempt at the same relationship rather than a wider
    # ring. A batch with no contacts spends nothing, so a member whose contacts
    # are known only once it settles still grows the ring then.
    ring = ct.depth > 1 && is_traced(infector) &&
        (
        _rings_by_contact(_trace_log(state)) ||
            !get(infector.state, :_ring_propagated, false)::Bool
    ) &&
        get(infector.state, :_ring_remaining, 0)::Int > 0
    actions = InterventionAction[]
    for (i, ind) in enumerate(contacts)
        ind.id == infector.id && continue
        _trace_pair!(
            ct, state, infector, ind, rng, actions;
            ring, not_before = not_before === nothing ? -Inf : not_before[i]
        )
    end
    ring && !isempty(contacts) && (infector.state[:_ring_propagated] = true)
    admit_trace_actions!(ct, state, actions)
    return nothing
end

"""
    admit_trace_actions!(tracer, state, actions)

For extension authors: admit the follow-up `actions` (a vector of
[`EpiBranch.InterventionAction`](@ref)) that a tracer proposed in its own
[`trace_contacts!`](@ref EpiBranch.trace_contacts!), so that whatever wraps it
can ration them. A tracer written outside the package calls this at the end
of its `trace_contacts!`, in place of [`apply_actions!`](@ref
EpiBranch.apply_actions!), which would ignore the wrapper.

The actions are admitted by `tracer` itself, without a limit, unless a
[`CapacityConstrained`](@ref) or [`HeldCapacity`](@ref) is rationing it. Such a
wrapper records itself in `state.scratch` while the call to the wrapped tracer
runs, so a [`Scheduled`](@ref) in between still finds it, and the actions are
then admitted through the wrapper against its budget. `tracer` is the innermost
intervention, the one that the `trace_contacts!` of the wrapper hands the call
to.
"""
function admit_trace_actions!(tracer::AbstractIntervention, state, actions)
    isempty(actions) && return nothing
    admitter = get(state.scratch, (:trace_admitter, tracer), tracer)
    admit_actions!(admitter, state, actions)
    return nothing
end

# Forwarded to the action so a `TraceAction` that needs to follow a contact
# up later, such as a test some days after the trace, can propose its own
# further actions through the ordinary schedule and capacity funnel, apart
# from the trace's own immediate follow-up `admit_trace_actions!` admits.
function intervention_actions(ct::ContactTracing, state, candidates)
    return intervention_actions(ct.action, state, candidates)
end

# `ContactTracing` always defines its own `intervention_actions` method,
# forwarding to `ct.action` above. It asks the action whether it has anything
# to propose: a plain `Quarantine` or `FlagOnly` has nothing, and would
# otherwise cost the race a per-settled-case call. An action that
# defines `intervention_actions` is inferred to discover actions, as an
# intervention is.
discovers_actions(ct::ContactTracing) = discovers_actions(ct.action)

discovers_actions(a::TraceAction) = _stored_traits(typeof(a)).discovers_actions

# Forwarded so a `TraceAction` can read what a contact's own settlement
# fixes, such as a test result that depends on whether the contact turned out
# to be infected. A contact traced from its own infector always settles after
# being traced, so whatever the trace recorded on it already stands; one
# reached only through a wider ring can already be settled, in which case
# this has already run for it (see the docstring).
function on_infection_settled!(ct::ContactTracing, individual, state, rng)
    return on_infection_settled!(ct.action, individual, state, rng)
end

"""A quarantined contact stops transmitting from its quarantine time. A
contact recorded with `FlagOnly` is removed only once [`Isolation`](@ref)
isolates it. A quarantine that is never released ends the person's
infectious period. With a finite `duration` (see [`Quarantine`](@ref)) each of
their contacts during quarantine is blocked and they transmit again once
released, as with [`Isolation`](@ref)."""
function infectious_removal_time(t::_Tracing, ind::Individual)
    t_removal = Inf
    isone(removal_block_probability(t.action)) || return t_removal
    for key in _trace_removal_keys(t.action)
        t_removal = min(t_removal, permanent_removal_time(ind, key))
    end
    return t_removal
end

# As for `Isolation`: a quarantine's recorded stretches are append-only.
binding_release(::_Tracing) = true

removal_gap_host_times(t::_Tracing) = removal_gap_host_times(t.action)
removal_gap_host_times(::TraceAction) = ()
removal_gap_host_times(::Quarantine) = (QUARANTINE_STRETCHES_KEY,)
removal_block_probability(t::_Tracing) = removal_block_probability(t.action)
removal_block_probability(q::Quarantine) = 1.0 - q.post_quarantine_transmission

removal_gap_host_times_withdrawn(t::_Tracing) = removal_gap_host_times_withdrawn(t.action)
removal_gap_host_times_withdrawn(::TraceAction) = ()
# `apply_trace!` keeps the shared history `set_isolated!` writes as well as
# its own key, so a releasing quarantine leaves a stretch on
# `REMOVAL_STRETCHES_KEY` too. Since `QUARANTINE_STRETCHES_KEY` already names
# the same days, the shared one is withdrawn rather than read twice.
removal_gap_host_times_withdrawn(::Quarantine) = (REMOVAL_STRETCHES_KEY,)

# Where the action recorded the removals this tracing should honour. An action
# written outside the package names its own key, as the built-in quarantine
# does, and both the window and the per-contact risk read it. One that names
# none and still removes the contact is read from the shared history
# `set_isolated!` keeps, which is where such an action will have recorded, so a
# quarantine it never releases goes on closing the window as it did before this
# seam existed. One it does release leaves the window open with nothing taken
# out of the exposure, which `infection_likelihood_compatible`'s `false`
# default keeps out of a likelihood.
# That fallback cannot tell the action's own stretches from another removal's,
# so an action composed with a leaky `Isolation` blocks the isolation's days
# fully as well; naming a key is what separates them.
function _trace_removal_keys(action::TraceAction)
    keys = removal_gap_host_times(action)
    return isempty(keys) ? (REMOVAL_STRETCHES_KEY,) : keys
end

# A quarantine that lapses leaves the window open above, and the stretches it
# removed the case for are blocked per contact here instead. One with no
# release is blocked here too, from its own start and never released.
function competing_risk(t::_Tracing, parent, contact, state)
    keys = _trace_removal_keys(t.action)
    block = removal_block_probability(t.action)
    length(keys) == 1 && return _removal_risks(parent, block, only(keys))
    risks = Risk[]
    for key in keys
        more = _removal_risks(parent, block, key)
        more === nothing || append!(risks, more)
    end
    return isempty(risks) ? nothing : risks
end

prevents_contact(t::_Tracing) = prevents_contact(t.action)

# A quarantine is a removal, so it reaches only the routes a removal can cut.
function risk_applies(::_Tracing, route)
    return removed_by_interventions(route)
end

"""With `depth > 1`, keep following traced contacts with ring budget left for
one more hop, whether or not they are themselves infected, so tracing can
reach their own contacts: an infected one may already be settled, with no
further turn at which it could be offered as a fresh ring root (see
`_walk_ring!` in sellke.jl). An uninfected one does not infect those contacts
either way. Returns the ids of those ring members (none for `depth == 1`)."""
function keep_active(ct::ContactTracing, state, targets, is_new)
    ct.depth > 1 || return ()
    ids = Int[]
    for t in targets
        is_traced(t) || continue
        get(t.state, :_ring_remaining, 0)::Int > 0 || continue
        walk_hops(t) < ct.depth || continue
        push!(ids, t.id)
    end
    return ids
end

# ── SourceTracing intervention ─────────────────────────────────────────

"""
    SourceTracing(eligibility, probability, delay, action)
    SourceTracing(; probability, delay, action,
                  eligibility = SymptomaticParent())

Trace a case back to its own infector, once the case itself meets
`eligibility`, and act on the infector found this way (quarantine or just
record it). Where [`ContactTracing`](@ref) reaches forward, to the people a
case infects, `SourceTracing` reaches backward, to the person who infected it,
through the same [`TraceEligibility`](@ref), [`TraceRate`](@ref)
and [`TraceAction`](@ref) protocol: `eligibility` and its
timing are read off the case found eligible, as they are for
[`ContactTracing`](@ref), and the `action` is applied to its infector instead
of to a forward contact.

# Arguments
Same as [`ContactTracing`](@ref): `eligibility` (which cases are traced back,
default [`SymptomaticParent`](@ref)), `probability` (share of eligible cases
whose infector is found), `delay` and `action` (required).

# Differences between models

On every model the infector is found once the case itself is settled.
Quarantining it blocks what it has not yet transmitted and leaves any infection
already settled in place. A branching process runs on the same time-ordered
race, so it shortens the infector's remaining transmission there as well as on
the continuous-time household and network processes and the mass-action pools.
On those, an infector's contacts already proposed but not yet resolved are
checked against every intervention's [`competing_risk`](@ref) as each is
reached. An infector isolated this way is offered to [`ContactTracing`](@ref)
again, because its isolation began, or moved earlier, after it settled. Under [`OnIsolation`](@ref)
its other contacts are then traced forward from the time it is quarantined, as
for a case that isolated through testing.

# Examples
```julia
# Quarantine a case's own infector once the case is isolated
SourceTracing(
    probability = 0.7, delay = Exponential(1.0),
    action = Quarantine(duration = 14.0)
)
```

# Requirements and output

Same requirements as [`ContactTracing`](@ref) for the same `eligibility`. The
infector found this way is marked traced (and quarantined, under
[`Quarantine`](@ref)), with its `trace_time` and, under the key
`:source_traced_by`, the id of the case whose tracing reached it — the reverse
of [`ContactTracing`](@ref)'s `:traced_by`, which always names an earlier-
infected node. `:source_traced_by` is kept separate because it names a later
one instead.
"""
struct SourceTracing{
        E <: TraceEligibility, F <: TraceRate, D, A <: TraceAction,
    } <: _Tracing
    eligibility::E
    trace_rate::F
    delay::D
    action::A

    function SourceTracing(
            eligibility::TraceEligibility, probability, delay,
            action::TraceAction
        )
        rate = _trace_rate(probability)
        return new{typeof(eligibility), typeof(rate), typeof(delay), typeof(action)}(
            eligibility, rate, delay, action
        )
    end
end

_tracer_owner(::SourceTracing) = :source

function SourceTracing(;
        probability,
        delay,
        action::TraceAction,
        eligibility::TraceEligibility = SymptomaticParent()
    )
    return SourceTracing(eligibility, probability, delay, action)
end

# `trace_contacts!` below traces backward; the forward ring walk the race
# builds for `traces_contacts` has nothing for `SourceTracing` to do.
# `traces_source` asks the race to call `trace_contacts!` through a second
# route instead (see `trace_contacts!`'s docstring).
traces_contacts(::SourceTracing) = false
traces_source(::SourceTracing) = true
removes_source(st::SourceTracing) = removes_source(st.action)

# Both write `intervention_time` for the isolation they set. They ask for a
# capacity key but write no `resolve_individual!` of their own.
for T in (ContactTracing, SourceTracing)
    @eval time_aware(::$T) = true
    @eval resolves_under_capacity(::$T) = false
    @eval has_competing_risk(::$T) = true
end
discovers_actions(::SourceTracing) = false

"""Trace `case` back to its own infector, named in `contacts` as the race
offers it (see [`traces_source`](@ref EpiBranch.traces_source)): the same
eligibility, probability, delay and action [`ContactTracing`](@ref) would use
for a forward trace, applied instead to the single contact offered here."""
function trace_contacts!(st::SourceTracing, state, case, contacts, not_before = nothing)
    rng = state.rng
    actions = InterventionAction[]
    for (i, source) in enumerate(contacts)
        # The race also calls every intervention's `trace_contacts!`
        # unconditionally in the ordinary *forward* role, with `case`'s real
        # contacts — the one `traces_contacts(::SourceTracing) = false`
        # cannot prevent, since that trait only gates whether the race
        # bothers to gather contacts at all. Acting only on the single
        # element that actually is `case`'s own infector makes a forward call
        # a no-op here: no real contact of `case` ever has that id, since its
        # infector is, on every built-in model, already settled by the time
        # `case` reaches anyone new.
        source.id == case.parent_id || continue
        is_eligible(st.eligibility, case, source, state) || continue
        trace_rng = stream(rng, (case.id, source.id), :traced)
        iszero(traces(st.trace_rate, case, source, state, trace_rng)) && continue
        trace_delay = _sample_time(
            st.delay, stream(rng, (case.id, source.id), :trace_delay), case
        )
        base = trigger_time(st.eligibility, case, source, state)
        nb = not_before === nothing ? -Inf : not_before[i]
        trace_time = max(base, nb) + trace_delay
        # Recorded before the action runs, as `ContactTracing` does, so that
        # an action reading the contact's own state, such as a `Quarantine`
        # `duration` function, can see it.
        _record_trace_time!(source, trace_time, :source)
        if isfinite(trace_time)
            push!(actions, _trace_action(st, source, trace_time, case.id))
        else
            _apply_trace!(
                st.action, source, state, trace_time,
                stream(rng, (case.id, source.id), (:trace_action, :source)), :source
            )
        end
        # The reverse of `ContactTracing`'s `:traced_by`: `source` was found
        # through `case`, a later-infected node, so it is kept under its own
        # key rather than break `compute_trace_level!`'s invariant that
        # `:traced_by` always points to an earlier one.
        source.state[:source_traced_by] = case.id
    end
    admit_trace_actions!(st, state, actions)
    return nothing
end
