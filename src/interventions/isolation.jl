# ── Trait protocol for isolation ────────────────────────────────────
#
# Eligibility, test sensitivity and the onset-to-isolation delay are
# dispatched seams, documented on `Isolation`. Post-isolation transmission and
# `duration` stay scalar parameters: they modify the competing risk's block
# probability and release time without changing the policy shape.

"""
    IsolationEligibility

Rule for which cases can draw a test result: [`SymptomaticOnly`](@ref) (the
default) or [`AllCases`](@ref). It is a [`TraceEligibility`](@ref), so rules
combine with `&`, `|` and `!` as for tracing, and any [`TraceEligibility`](@ref)
rule, such as [`OnSymptomOnset`](@ref), can be given to [`Isolation`](@ref). A
rule that reads state written by another step, such as [`OnIsolation`](@ref),
sees that state as it stands when the case is created. With the default
[`AfterSymptomOnset`](@ref) trigger, isolation is timed from symptom onset and
a case with no onset is never isolated. [`AfterPositiveTest`](@ref) has no such limit. Whether an eligible case is
isolated also depends on the `test_sensitivity` of the intervention.

To write a new rule, define a subtype and a method of
[`is_eligible_for_isolation`](@ref EpiBranch.is_eligible_for_isolation).
"""
abstract type IsolationEligibility <: TraceEligibility end

"""
    is_eligible_for_isolation(eligibility, individual, state) -> Bool

Whether this case can be isolated under the eligibility rule (`true` by
default).
"""
is_eligible_for_isolation(::IsolationEligibility, individual, state) = true
function is_eligible_for_isolation(e::TraceEligibility, individual, state)
    return is_eligible(e, individual, nothing, state)::Bool
end

function is_eligible(e::IsolationEligibility, infector, contact, state)
    return is_eligible_for_isolation(e, infector, state)
end

"""
    records_isolation(eligibility, individual, state, isolation_time) -> Bool

Whether an isolation at `isolation_time` counts as a detection of the case.
The case stops transmitting from `isolation_time` either way; this decides
only whether [`is_isolated`](@ref) reports it, and so whether tracing, group
vaccination, line lists and detection counts see it. By default an isolation
at or after the case's own [`outcome_time`](@ref) (recovery or death) is not
counted, since isolating someone who has already recovered or died is not a
detection.

Define a method to count a late detection anyway. Post-mortem detection is the
usual reason, as with an Ebola death found at burial, which triggers tracing:

```julia
struct DetectAfterOutcome <: EpiBranch.IsolationEligibility end
EpiBranch.is_eligible_for_isolation(::DetectAfterOutcome, ind, state) =
    !is_asymptomatic(ind)
EpiBranch.records_isolation(::DetectAfterOutcome, ind, state, t) = true
```
"""
function records_isolation(::TraceEligibility, individual, state, isolation_time)
    return isolation_time < outcome_time(individual)
end

"""Only symptomatic cases can be isolated (the default for [`Isolation`](@ref))."""
struct SymptomaticOnly <: IsolationEligibility end
is_eligible_for_isolation(::SymptomaticOnly, ind, state) = !is_asymptomatic(ind)

"""Every case is eligible to draw a test result, including asymptomatic ones.

`AllCases` widens who draws `:test_positive`. With the default
[`AfterSymptomOnset`](@ref) trigger, isolation is timed from symptom onset and a
case with no onset is still not isolated. To isolate screened cases without
symptoms, pair it with [`AfterPositiveTest`](@ref)."""
struct AllCases <: IsolationEligibility end

# Fields an eligibility rule reads beyond the onset time every isolation needs.
# A custom rule extends `required_fields` for its own type; the default is none.
required_fields(::SymptomaticOnly) = [:asymptomatic]

# ── When isolation starts ───────────────────────────────────────────

"""
    IsolationTrigger

The event an [`Isolation`](@ref) is timed from: [`AfterSymptomOnset`](@ref)
(the default) or [`AfterPositiveTest`](@ref). The case is isolated at the
reference time of the trigger plus the `delay` of the isolation. Triggers
combine with `|` (the earliest of them) and `&` (the latest of them).
`AfterSymptomOnset() | AfterPositiveTest()` isolates at whichever comes first.
A trigger that never happens for a case is ignored by `|`, while with `&` the
case is not isolated. There is no `!`, because a trigger is a time and not a
condition.

To write a new trigger, define a subtype and a method of
[`isolation_reference_time`](@ref EpiBranch.isolation_reference_time), and
extend `EpiBranch.required_fields` for any case field it reads and
[`required_transitions`](@ref) for any step of the progression that writes it.
"""
abstract type IsolationTrigger end

"""
    isolation_reference_time(trigger, individual, state) -> Float64

The time the isolation delay is counted from for this case. `NaN` or `Inf`
means the trigger never happens for the case, which is then not isolated
through it.
"""
function isolation_reference_time end

"""Isolate a case `delay` after its symptom onset (the
default for [`Isolation`](@ref)). A case with no onset is not isolated."""
struct AfterSymptomOnset <: IsolationTrigger end
isolation_reference_time(::AfterSymptomOnset, individual, state) = onset_time(individual)

"""
    AfterPositiveTest(; name = :test)

Isolate a case when its test result comes back positive: the sampling time
that the [`Testing`](@ref) step called `name` records in `:<name>_time`, plus
the `delay` of the isolation. The delay then stands for the
turnaround from sample to result. The result is read from `:<name>_result`.
A case never tested has a time of `Inf`. A case with a negative result is not
isolated through the test. With several `Testing` steps, `name` picks the one
that starts isolation. The trigger needs no symptoms: pair it with
`eligibility = AllCases()` to isolate screened cases without them.
`test_sensitivity` still applies on top of the recorded result.
"""
struct AfterPositiveTest <: IsolationTrigger
    name::Symbol
end
AfterPositiveTest(; name::Symbol = :test) = AfterPositiveTest(name)

function isolation_reference_time(t::AfterPositiveTest, individual, state)
    st = individual.state
    get(st, Symbol(t.name, :_result), false)::Bool || return Inf
    return _state_real(st, Symbol(t.name, :_time), Inf)
end

"""Isolate at the earliest reference time of the listed triggers. Usually
written `a | b`."""
struct FirstOf{T <: Tuple} <: IsolationTrigger
    triggers::T
    FirstOf(triggers...) = new{typeof(triggers)}(triggers)
end

"""Isolate at the latest reference time of the listed triggers, so only once
all of them have happened. Usually written `a & b`."""
struct LastOf{T <: Tuple} <: IsolationTrigger
    triggers::T
    LastOf(triggers...) = new{typeof(triggers)}(triggers)
end

Base.:|(a::IsolationTrigger, b::IsolationTrigger) = FirstOf(a, b)
Base.:&(a::IsolationTrigger, b::IsolationTrigger) = LastOf(a, b)

# `NaN` counts as never.
function _reference_or_never(t, individual, state)
    r = isolation_reference_time(t, individual, state)
    return isnan(r) ? oftype(r, Inf) : r
end

function isolation_reference_time(f::FirstOf, individual, state)
    return minimum(t -> _reference_or_never(t, individual, state), f.triggers)
end
function isolation_reference_time(f::LastOf, individual, state)
    return maximum(t -> _reference_or_never(t, individual, state), f.triggers)
end

# Fields a trigger reads. A custom trigger extends this for its own type.
required_fields(::IsolationTrigger) = ()
required_fields(t::Union{FirstOf, LastOf}) =
    reduce(union, (required_fields(c) for c in t.triggers); init = Symbol[])
required_fields(::AfterSymptomOnset) = (:onset_time,)
required_fields(t::AfterPositiveTest) = [Symbol(t.name, :_time), Symbol(t.name, :_result)]

required_transitions(::IsolationTrigger) = ()
required_transitions(t::AfterPositiveTest) = (Testing => t.name,)
required_transitions(t::LastOf) =
    Tuple(unique(Iterators.flatten(required_transitions(c) for c in t.triggers)))
# Each part can start the isolation alone, so only what every part needs is needed.
required_transitions(t::FirstOf) =
    Tuple(mapreduce(c -> collect(Any, required_transitions(c)), intersect, t.triggers))

"""
    AtTestTime(f)

Mark a `test_sensitivity` of [`Isolation`](@ref) as drawn at the test time.
`f` is a function `(rng, ind, t) -> probability`, called once the case's test
time `t` (the trigger plus `delay`, on the simulation clock) is known. It
can read the within-host load of the case at that time. A plain function
`(rng, ind) -> ...`, a number or a distribution is still drawn when the case is
created. A case with no finite test time, or that is not eligible, stays
negative. The analytic effect of the isolation refuses it.

# Examples
```julia
detect = AtTestTime((rng, ind, t) -> min(1.0, EpiBranch.trajectory_value(ind, t - ind.infection_time) / 1.5))
Isolation(delay = 1.0, duration = Inf, test_sensitivity = detect)
```
"""
struct AtTestTime{F}
    f::F
end

# ── Isolation intervention ──────────────────────────────────────────

"""
    Isolation(; delay, duration,
              trigger = AfterSymptomOnset(),
              eligibility = SymptomaticOnly(), test_sensitivity = 1.0,
              post_isolation_transmission = 0.0, prevents_contact = true)

Isolate cases a delay after a trigger, symptom onset by default, so they stop (or reduce) onward
transmission. Isolation applies to cases; traced contacts who are not yet
known cases are quarantined through [`ContactTracing`](@ref).

# Arguments
- `delay`: days from the trigger to isolation, from symptom
  onset by default (from the sample for [`AfterPositiveTest`](@ref), where it
  is the turnaround). A number,
  a distribution such as `Exponential(2.0)` (mean 2 days), or a function of
  the random number generator and the individual, `(rng, ind) -> ...`, drawn
  for each case. The function can read information another intervention has
  recorded on the case, for example to shorten the delay once a case in the
  same household has been detected.
- `duration` (required): days a case stays isolated before release.
  A number, a distribution or a function `(rng, ind) -> ...`. `Inf` isolates
  for good; with zero the case is still recorded as isolated, so tracing can
  start from it, but no transmission is prevented. There is no default
  because indefinite isolation is a modelling choice to make explicitly.
- `trigger`: what the delay is counted from, [`AfterSymptomOnset`](@ref)
  (default) or [`AfterPositiveTest`](@ref) (combined with `|` or `&`: see
  [`IsolationTrigger`](@ref)), which isolates a case when a
  positive result comes back, with or without symptoms. `AfterPositiveTest(name = :pcr)`
  follows the [`Testing`](@ref) step called `:pcr`.
- `eligibility`: who can be isolated, [`SymptomaticOnly`](@ref) (default),
  [`AllCases`](@ref) or any [`TraceEligibility`](@ref) rule, which can be
  combined with `&`, `|` and `!`. `AllCases` lets asymptomatic cases draw a test
  result. With the
  default [`AfterSymptomOnset`](@ref) trigger they are still not isolated, as
  isolation is timed from symptom onset. Use [`AfterPositiveTest`](@ref) to
  isolate them.
- `test_sensitivity`: probability that an eligible case is detected and
  isolated (default 1). A number, a distribution or a function
  `(rng, ind) -> ...`, drawn once per case. `AtTestTime((rng, ind, t) -> ...)`
  is drawn once the test time `t` (trigger plus `delay`) is known and can read
  the within-host load of the case at that time. A [`Testing`](@ref) step in the
  model's `progression` can be given instead: a case is then detected when its
  own test, taken from its within-host trajectory, is positive. Isolation still
  starts `delay` after the trigger. Analytic effects
  (`analytic_offspring_effect`) need a number or a distribution and refuse this form.
  To time isolation from a test result, use `trigger = AfterPositiveTest(name)`.
- `post_isolation_transmission`: fraction of normal transmission that
  continues while isolated, between 0 and 1 (default 0, perfect isolation;
  0.25 would be leaky isolation). It can be a number, a distribution or a
  function `(rng, ind) -> ...`, and is drawn once per case. Likelihoods
  require a number.
- `prevents_contact`: whether an isolated case has no contact with the people
  it would have infected (default `true`, as in hospital), so the contacts the
  isolation blocks are left out of [`contacts`](@ref) and tracing does not
  reach them. Set it to `false` for isolation at home, where household
  contacts continue: the isolation still prevents infection, but the contact
  is recorded and can be traced. See [`prevents_contact`](@ref EpiBranch.prevents_contact).

After a finite `duration` the case transmits again at its normal
rate from the release time ([`isolation_release_time`](@ref)) until its
infectious period ends. A finite duration therefore gives the same result as
`Inf` only when the case stops being infectious before it is released.

An isolation at or after the case's own outcome (recovery, death or any other
terminal [`Transition`](@ref)) still stops transmission, so a route that
opens at the outcome, such as a funeral, is cut. It does not count as a
detection: [`is_isolated`](@ref) stays `false`, so `OnIsolation` tracing and
the line list do not count it.
[`records_isolation`](@ref EpiBranch.records_isolation) makes that choice and
can be changed through a custom eligibility rule.

Wrap it in [`OnRoutes`](@ref) to isolate a case out of only some of a model's
named routes, for example community contact while household contact
continues.

# Examples
```julia
iso = Isolation(delay = Exponential(2.0), duration = Inf)
model = BranchingProcess(NegBin(2.5, 0.16), LogNormal(1.6, 0.5))
spec = ModelSpec(model; interventions = [iso], attributes = clinical_presentation(incubation_period = LogNormal(1.5, 0.5)))
state = simulate(spec; max_cases = 500)

# Leaky isolation lasting 14 days; AllCases lets every case draw a test result,
# with the default trigger only cases with an onset are isolated
Isolation(
    delay = 1.0, duration = 14.0,
    eligibility = AllCases(), post_isolation_transmission = 0.25,
)
```

For extension authors: the case records `:isolated`, `:isolation_time`,
`:isolation_release_time` and `:test_positive` in `ind.state`.
"""
struct Isolation{T <: IsolationTrigger, E <: TraceEligibility, D, S, P, U} <: AbstractIntervention
    trigger::T
    eligibility::E
    delay::D
    test_sensitivity::S
    post_isolation_transmission::P
    duration::U
    prevents_contact::Bool
end

function Isolation(;
        delay,
        duration,
        trigger::IsolationTrigger = AfterSymptomOnset(),
        eligibility::TraceEligibility = SymptomaticOnly(),
        test_sensitivity = 1.0,
        post_isolation_transmission = 0.0,
        prevents_contact::Bool = true
    )
    _check_not_nan(delay, "delay")
    _check_not_nan(duration, "duration")
    _check_probability(test_sensitivity, "test_sensitivity")
    _check_probability(post_isolation_transmission, "post_isolation_transmission")
    post_isolation_transmission isa Real &&
        (post_isolation_transmission = float(post_isolation_transmission))
    return Isolation(
        trigger, eligibility, delay, test_sensitivity,
        post_isolation_transmission, duration, prevents_contact
    )
end

prevents_contact(iso::Isolation) = iso.prevents_contact

required_transitions(iso::Isolation) = Tuple(
    unique((required_transitions(iso.trigger)..., (iso.test_sensitivity isa Testing ? (Testing,) : ())...))
)

required_fields(iso::Isolation) = union(
    required_fields(iso.trigger), required_fields(iso.eligibility)
)
# Read from the entry recorded for this isolation, not the folded span. While
# a quarantine stands, `isolation_time` is the start of the quarantine, which
# can precede the start of this isolation.
intervention_time(::Isolation, ind::Individual) =
    _state_real(ind.state, :_isolation_start, Inf)

time_aware(::Isolation) = true
resolves_under_capacity(::Isolation) = false
discovers_actions(::Isolation) = false
# Isolation acts on the case itself and needs no contacts, so a capacity
# wrapper around it gives no warning on a model without contacts.
needs_contacts(::Isolation) = false
has_competing_risk(::Isolation) = true

# Perfect isolation removes a case from onward transmission at its isolation
# time, so a continuous-time model closes the infectious window there. Leaky
# isolation (`post_isolation_transmission > 0`) only reduces transmission, which
# the window cannot express, so it contributes no removal in that setting.
#
# A window cannot reopen once closed (see `_route_close`), so a removal that is
# due to lapse — whether before the case was even infected or partway through
# an already-open window — must not close it: closing it at the isolation time
# would take the case out of transmission for good, when the removal itself
# only takes it out until the release. The per-contact `competing_risk` below
# is release-aware throughout, on every transmission model, and blocks the
# isolated interval instead. The window closes here only for a removal with no
# release to leave it for.
function infectious_removal_time(iso::Isolation, ind::Individual)
    iso.post_isolation_transmission == 0 || return Inf
    return permanent_removal_time(ind, ISOLATION_STRETCHES_KEY)
end

"""An isolated infector does not infect a contact while isolated, from its
isolation time until its [`isolation_release_time`](@ref) (never released when
`duration` is `Inf`). Each such contact is prevented with probability
`1 - post_isolation_transmission`."""
function competing_risk(iso::Isolation, parent, contact, state)
    return _removal_risks(parent, 1.0 - _leak(iso.post_isolation_transmission, parent), _stretch_key(iso))
end

_leak(leak::Real, ind) = leak
_leak(leak, ind) = ind.state[:_post_isolation_transmission]

# Each kind of isolation reads its own stretches separately from quarantine
# and removals with a different block probability.
function _stretch_key(iso::Isolation)
    return iso.post_isolation_transmission == 0 ?
        ISOLATION_STRETCHES_KEY : LEAKY_REMOVAL_STRETCHES_KEY
end

# When a test-positive case isolates itself: the trigger time plus the delay.
function _self_isolation_time(iso::Isolation, individual, state)
    reference = isolation_reference_time(iso.trigger, individual, state)
    delay = _isolation_delay(
        iso, stream(state.rng, individual.id, (:isolation, :delay)), individual, reference
    )
    return reference + delay
end

# The likelihood reads the stretch a lapsing isolation removed the host for.
# Perfect isolation with a duration of `Inf` leaves no stretch to read, the
# window closing at the isolation's own start instead, and the layer records
# nothing extra for it. A recorded stretch is append-only, so the release it
# reports binds.
binding_release(::Isolation) = true

# Leaky isolation blocks only this fraction of transmission over its
# stretches (see `EpiBranch.removal_block_probability`); perfect isolation
# blocks all of it, the default. `household_offspring`
# uses this fraction too, to weight a stretch's contribution to a case's
# community-infectious person-time.
removal_block_probability(iso::Isolation) =
    _block_probability(iso.post_isolation_transmission)
_block_probability(leak::Real) = 1.0 - leak
function _block_probability(leak)
    throw(
        ArgumentError(
            "a likelihood needs `post_isolation_transmission` to be a number, " *
                "not a distribution or a function of the individual"
        )
    )
end

function removal_gap_host_times(iso::Isolation)
    # Leaky isolation never closes the window (its block is per contact
    # regardless of duration), so it always has a stretch to read. That
    # stretch is recorded under its own key, keeping a likelihood from
    # mistaking it for a complete removal. Perfect isolation with a duration
    # of `Inf` closes the window instead and has no stretch of its own to add.
    iso.post_isolation_transmission == 0 || return (LEAKY_REMOVAL_STRETCHES_KEY,)
    iso.duration === Inf && return ()
    return (ISOLATION_STRETCHES_KEY,)
end

# Leaky isolation's residual block stands in for the removal perfect isolation
# makes, so it reaches the same routes: those the case is isolated from.
risk_applies(::Isolation, route) = removed_by_interventions(route)

function reset!(::Isolation, ind::Individual)
    # Only undo an isolation this Isolation set, named by the handle it kept
    # when it recorded one. Withdrawing exactly that entry leaves any
    # quarantine Isolation was layered over, or layered under, standing on
    # its own record untouched. Resetting unconditionally would
    # un-quarantine a validly-traced contact when a Scheduled(Isolation) sees
    # its pre-start isolation time.
    handle = get(ind.state, :_isolation_handle, nothing)
    handle === nothing && return nothing
    withdraw_removal!(ind, handle)
    delete!(ind.state, :_isolation_handle)
    delete!(ind.state, :_isolation_start)
    return nothing
end

function initialise_individual!(iso::Isolation, individual, state)
    clear_isolated!(individual)
    delete!(individual.state, :_isolation_handle)
    delete!(individual.state, :_isolation_start)
    _draw_test_positive!(iso, individual, state)
    _draw_leak!(iso.post_isolation_transmission, individual, state)
    return nothing
end

# A reinfection redraws the test result and ends the earlier episode's own
# self-isolation, but leaves any quarantine standing on the person alone.
function initialise_episode!(iso::Isolation, individual, state)
    reset!(iso, individual)
    _draw_test_positive!(iso, individual, state)
    _draw_leak!(iso.post_isolation_transmission, individual, state)
    return nothing
end

_draw_leak!(::Real, individual, state) = nothing
function _draw_leak!(leak, individual, state)
    rng = stream(state.rng, individual.id, (:isolation, :leak))
    p = sample_value(leak, rng, individual)
    0 <= p <= 1 || throw(
        ArgumentError(
            "`post_isolation_transmission` drew $p; it is a probability and must lie in [0, 1]"
        )
    )
    individual.state[:_post_isolation_transmission] = p
    return nothing
end

function _draw_test_positive!(iso::Isolation, individual, state)
    if is_eligible_for_isolation(iso.eligibility, individual, state)
        rng = stream(state.rng, individual.id, (:isolation, :test))
        individual.state[:test_positive] =
            _draw_test_positive(iso.test_sensitivity, rng, individual)
    else
        individual.state[:test_positive] = false
    end
    return nothing
end

# `test_sensitivity` as a probability: drawn once per case when the case is
# created.
function _draw_test_positive(sensitivity, rng, individual)
    return _draw_below(rng, sample_value(sensitivity, rng, individual))
end

# `AtTestTime` marks a sensitivity that waits for the test time. A plain
# function of any arity is still drawn at creation.
_draw_test_positive(::AtTestTime, rng, individual) = false

# Progression-step and test-time sensitivities are read once the progression
# has resolved, not drawn at creation.
_read_test_positive!(sensitivity, iso, individual, state) = nothing
function _read_test_positive!(s::AtTestTime, iso, individual, state)
    t = _self_isolation_time(iso, individual, state)
    rng = stream(state.rng, individual.id, (:isolation, :test))
    individual.state[:test_positive] = isfinite(t) &&
        is_eligible_for_isolation(iso.eligibility, individual, state) &&
        _draw_below(rng, s.f(rng, individual, t))
    return nothing
end
function resolve_individual!(iso::Isolation, individual, state)
    _read_test_positive!(iso.test_sensitivity, iso, individual, state)
    # An isolation already standing on the individual is a quarantine written by
    # `ContactTracing`: a case's contacts are traced when the *infector* is
    # settled, which is before the contact itself resolves. Self-isolation from
    # onset applies on top of it regardless of which started first: `_isolate!`
    # below records its own entry either way, read back merged with the
    # quarantine's where they overlap and apart from it where they do not. That
    # way a quarantine that ends, or never covered anything, before onset still
    # gets the case isolated.
    if _isolation_in_force(individual)
        is_test_positive(individual) || return nothing
        self_t = _self_isolation_time(iso, individual, state)
        isfinite(self_t) || return nothing
        _propose_isolation!(iso, individual, state, self_t)
        return nothing
    end

    # Three isolation pathways, each independent:
    #   - test_isolation_time:  trigger time + delay, occurs iff test_positive
    #   - traced_isolation_time: set by the FlagOnly action of ContactTracing
    #     or by any intervention through `flag_for_isolation!`,
    #     for traced contacts, occurs iff contact was traced and has an onset
    # Isolation occurs at the earlier of any active pathway. A
    # test-negative-but-traced contact is still isolated via tracing.
    #
    # The traced pathway isolates a flagged contact once it has symptoms, so a
    # contact with no onset never isolates through it. That includes a contact
    # whose infection was aborted before onset, after the trace had already
    # recorded its expected onset. A continuous-time model traces a contact
    # before its own infection is settled, when the onset is not yet known, so
    # the recorded time is held back to the onset.
    onset = onset_time(individual)
    traced_time = isnan(onset) ? Inf : _traced_isolation_at(individual, onset)
    _note_flags_weighed!(individual)
    # A trigger that never happens for the case gives `NaN`, which must not
    # swallow a traced isolation in the `min` below.
    test_time = is_test_positive(individual) ?
        _self_isolation_time(iso, individual, state) : Inf
    isnan(test_time) && (test_time = Inf)
    final = min(test_time, traced_time)
    isfinite(final) || return nothing
    _propose_isolation!(iso, individual, state, final)
    # A wrapper that refused it leaves the person with no isolation, though a
    # later time might be admitted.
    isfinite(intervention_time(iso, individual)) && return nothing
    _note_refused!(state, individual, final)
    times = promote_type(typeof(final), typeof(test_time))[]
    isnan(onset) || _add_flag_times!(times, individual, onset, -Inf, 0)
    isfinite(test_time) && push!(times, test_time)
    _propose_first_admitted!(iso, individual, state, times)
    return nothing
end

# The isolation as an action. Its duration is drawn here so `held_for` can read it.
struct _IsolateClaim{I <: Isolation, D <: Real}
    iso::I
    duration::D
end
function (c::_IsolateClaim)(individual, time, state)
    _isolate!(c.iso, individual, state, time, c.duration)
    return nothing
end

# Add to `times` the days the unread flags ask for isolation, from `not_before`.
# A flag for a day already past is left out, and does not stand in the way of a
# later one. A flag set without `flag_for_isolation!` has no `until` and is not
# listed.
function _add_flag_times!(times, individual, onset, not_before, weighed)
    flags = _isolation_flags(individual)
    flags === nothing && return times
    for (time, until, delay) in view(flags, (weighed + 1):length(flags))
        onset <= until || continue
        due = max(time, onset) + delay
        due >= not_before && push!(times, due)
    end
    return times
end

# A trace can flag a case already settled. `resolve_individual!` read the
# flags there were then; a later one is weighed the same way, against the
# isolation that came of them. An isolation moved earlier keeps the duration
# it was given, so the flag costs no draw a flag found at settling would not.
function on_late_trace!(iso::Isolation, individual::Individual{T}, state) where {T}
    # A walk offers a person many times, and a flag is read once.
    flags = _isolation_flags(individual)
    flags === nothing && return nothing
    weighed = _flags_weighed(individual)
    length(flags) == weighed && return nothing
    onset = onset_time(individual)
    isnan(onset) && return nothing
    # Everything before the clock has been played out: the person's contacts
    # up to it were made while they were not isolated.
    times = T[]
    _add_flag_times!(times, individual, onset, state.max_infection_time, weighed)
    _note_flags_weighed!(individual)
    # As in `resolve_individual!`, a quarantine leaves only the isolation a
    # positive test brings.
    _quarantine_stands(individual) && return nothing
    current = intervention_time(iso, individual)
    filter!(time -> time < current && !_is_refused(individual, time), times)
    isempty(times) && return nothing
    standing = standing_effect(iso, individual)
    standing === nothing || reset!(iso, individual)
    # A wrapper that refuses every earlier time puts back what stood.
    duration = standing === nothing ? nothing : standing[4] - standing[3]
    _propose_first_admitted!(iso, individual, state, times, duration)
    return nothing
end

# Propose each of `times` in turn, earliest first, until the isolation is
# admitted. A wrapper that refuses a time says how long it would go on
# refusing, and a time within that is not proposed again.
function _propose_first_admitted!(iso::Isolation, individual, state, times, duration = nothing)
    sort!(times)
    for time in times
        _is_refused(individual, time) && continue
        _propose_isolation!(iso, individual, state, time, duration)
        isfinite(intervention_time(iso, individual)) && return nothing
        _note_refused!(state, individual, time)
    end
    return nothing
end

# How many of a person's flags `Isolation` has weighed. A flag is read once,
# however often the person is offered.
_flags_weighed(individual) = get(individual.state, :_isolation_flags_weighed, 0)::Int
function _note_flags_weighed!(individual)
    flags = _isolation_flags(individual)
    flags === nothing && return nothing
    individual.state[:_isolation_flags_weighed] = length(flags)
    return nothing
end

# The spans of days a wrapper refused an isolation for, from the first up to
# but not including the second.
function _is_refused(individual, time)
    spans = get(individual.state, :_isolation_refused, nothing)
    spans === nothing && return false
    return any(span -> span[1] <= time < span[2] || time == span[1], spans)
end
function _note_refused!(state, individual, time)
    span = hasproperty(state, :scratch) ?
        pop!(state.scratch, _REFUSED_SPAN_KEY, (time, time)) : (time, time)
    spans = get!(() -> Tuple{Real, Real}[], individual.state, :_isolation_refused)
    push!(spans, span)
    return nothing
end

# Whether an isolation other than this intervention's own is on record for
# `individual`, which is a quarantine written by tracing.
function _quarantine_stands(individual)
    entries = get(individual.state, :_removal_entries, nothing)
    entries === nothing && return false
    own = get(individual.state, :_isolation_handle, nothing)
    return any(entry -> entry[5] && entry[1] != own, entries)
end

# The removal entry of the isolation this intervention set, if any.
function standing_effect(::Isolation, individual)
    handle = get(individual.state, :_isolation_handle, nothing)
    handle === nothing && return nothing
    entries = individual.state[:_removal_entries]
    return entries[_find_removal_entry(entries, handle)]
end

function reinstate_effect!(::Isolation, individual, state, entry)
    _, key, start, release, _, unrecorded = entry
    individual.state[:_isolation_handle] =
        _set_isolated!(individual, start; release_time = release, key, unrecorded)
    individual.state[:_isolation_start] = start
    return nothing
end

function _propose_isolation!(iso::Isolation, individual, state, time, duration = nothing)
    hasproperty(state, :scratch) && delete!(state.scratch, _REFUSED_SPAN_KEY)
    duration === nothing && (
        duration = _removal_duration(
            iso.duration, state.rng, individual, "`Isolation`'s `duration`"
        )
    )
    action = InterventionAction(
        individual, time, (person, at, state) -> nothing; claim! = _IsolateClaim(iso, duration)
    )
    admit_trace_actions!(iso, state, [action])
    return nothing
end

# Remove the case from transmission at `time`, until `time + duration`, as
# its own entry, whether or not a removal already stands: a quarantine
# already in force keeps its own entry untouched, so `isolation_time` reads
# as the union of the two where they overlap or touch, and as this one alone
# where they do not: the later of the two, because a disjoint one earlier than
# `time` is already spent. The handle this entry gets is kept so a `reset!`
# can later withdraw exactly it, leaving any other entry be.
function _isolate!(iso::Isolation, individual, state, time, duration)
    release = time + duration
    unrecorded = !records_isolation(iso.eligibility, individual, state, time)
    handle = _set_isolated!(
        individual, time; release_time = release, key = _stretch_key(iso), unrecorded
    )
    individual.state[:_isolation_handle] = handle
    individual.state[:_isolation_start] = time
    return nothing
end
