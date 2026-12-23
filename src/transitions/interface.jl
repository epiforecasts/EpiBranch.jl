"""
Parent type of the steps in a case's natural history: [`Transition`](@ref),
[`Reporting`](@ref), [`Hospitalisation`](@ref), [`Recovery`](@ref) and
[`Death`](@ref). List several in a model's `progression`; each case passes
through them in order as it is settled, after its population characteristics
are set and before the interventions act on it.

Steps that end a case, such as death or recovery, are called terminal. When a
case could reach several terminal steps, the earliest one becomes its outcome
(`outcome` and `date_outcome` in the line list), so death and recovery
compete and whichever comes first wins.

Interventions are the policy applied to a case ([`AbstractIntervention`](@ref));
progression steps are the biology that happens to it. Writing a new kind of
step, such as loss to follow-up, needs the methods below.

Once a case has reached an outcome that ends its clinical course
([`ends_clinical_course`](@ref), true of [`Death`](@ref) only by default), an
event one of the other steps recorded for a later time is reset to "did not
happen". A [`Reporting`](@ref) is never cancelled, and neither is any event
after an outcome that leaves the course open, such as recovery.

# For extension authors

A new step defines `initialise_individual!` (set default state on a new case)
and `resolve_individual!` (draw whether and when the step happens, and write
the result to `individual.state` under keys it owns). A terminal step also
returns `true` from [`is_terminal`](@ref), implements
[`terminal_event`](@ref), and should implement [`terminal_target`](@ref) so the
check that every infectious window closes can see the new end state.

While a step resolves, it sees the same simulation state the interventions
do: `state.max_infection_time` at the case's infection time,
`state.current_generation` at its generation, and `state.cumulative_cases`
counting the cases settled up to and including it.
"""
AbstractClinicalTransition

"""Set the step's default state on a newly created case. Does nothing by default."""
initialise_individual!(::AbstractClinicalTransition, individual, state) = nothing

"""Draw whether and when this step happens to the case, and record it. Does nothing by default."""
resolve_individual!(::AbstractClinicalTransition, individual, state) = nothing

"""Whether this step ends the case (as death or recovery do). `false` by default."""
is_terminal(::AbstractClinicalTransition) = false

"""
    ends_clinical_course(transition::AbstractClinicalTransition) -> Bool

Whether reaching this terminal step as a case's outcome ends the case's clinical
course, cancelling every later event of its other steps except
[`Reporting`](@ref). `true` for [`Death`](@ref) and `false` by default. A
recovery or a terminal [`Transition`](@ref) therefore leaves later events standing.
"""
ends_clinical_course(::AbstractClinicalTransition) = false

"""
    terminal_target(transition::AbstractClinicalTransition) -> Union{Nothing, Symbol}

The end state a terminal step records, such as `:died`, known before any case
is simulated. Model checks use it to warn when an infectious window's `until`
misses an end state a case can reach. A terminal step that leaves this at the
default `nothing` is skipped by that warning. Non-terminal steps never need it.
"""
terminal_target(::AbstractClinicalTransition) = nothing

"""
    produced_states(transition::AbstractClinicalTransition) -> Tuple{Vararg{Symbol}}

The states this step can move a case into, known before any case is
simulated, such as `(:infectious,)`. The simulation reads it to find where an
infectious window opens (`infectious_from`), to warn about a window whose
`from` no step produces, and to see whether a progression can make a host
susceptible again (`:susceptible_again`, which lets the host be infected once
more from [`susceptible_again_time`](@ref)). A step written outside the
package declares what it produces by defining a method; a step that leaves
the default `()` is invisible to those checks. [`Transition`](@ref) returns
`(its state,)`.
"""
produced_states(::AbstractClinicalTransition) = ()

"""
    terminal_certainty(transition::AbstractClinicalTransition) -> Union{Bool, Missing}

Whether a terminal step, taken alone, is certain to occur once its anchor is
reached: `true` when nothing can stop it, `false` when a constant gate sits
below certainty, and `missing` (the default) when it depends on the individual.
"""
terminal_certainty(::AbstractClinicalTransition) = missing

# Whether a constant `probability` guarantees the gate it sits behind passes;
# a `Function`-valued one depends on the individual and so is unknowable here.
_certain_probability(p::Real) = isone(p)
_certain_probability(p) = missing

"""
    terminal_event(transition, individual) -> Union{Nothing, Tuple{Float64, Symbol}}

For a terminal step, the time (days since the start of the simulation) and
end state at which it would end this case, such as `(11.3, :died)`, or
`nothing` if it does not happen to this case. The earliest across all terminal
steps becomes the case's outcome, recorded as `:outcome` and `:outcome_time`.
Only called for terminal steps, after every step has been drawn.
"""
terminal_event(::AbstractClinicalTransition, individual) = nothing

"""
    required_fields(transition::AbstractClinicalTransition) -> Vector{Symbol}

Case information a step needs before it can run, for example `:onset_time`.
Each must be set by the model's `attributes` or recorded by another step in its
`progression`; if neither provides one, the simulation stops with an error when
it starts. None by default.
"""
required_fields(::AbstractClinicalTransition) = Symbol[]

"""
    censor_after_outcome!(transition::AbstractClinicalTransition, individual)

Reset `transition`'s own event to "did not occur" if the time it recorded
falls after `individual`'s `:outcome_time`. Default: no-op. Called only when the
outcome ends the clinical course ([`ends_clinical_course`](@ref)); never
reset for [`Reporting`](@ref).

Called once the simulation has resolved every transition for an
individual, for every transition with `is_terminal(transition) == false`,
right after `:outcome`/`:outcome_time` are set, and only when the winning
outcome ends the clinical course. For any other outcome it is not called at
all. A custom step that censors itself here is left alone after a `Recovery`
or a terminal `Transition`. A terminal transition's own
candidate is exactly what decided the outcome (or lost to an earlier one),
so it is never censored this way. The
built-ins ([`Hospitalisation`](@ref), [`Reporting`](@ref), and a non-terminal
[`Transition`](@ref)) reset their own flag to `false` and time to `Inf`,
which is what [`transition_loglik`](@ref EpiBranch.transition_loglik) then
reads as a censored (rather than occurred) event, keeping a simulated
individual's state and its likelihood in agreement. A custom non-terminal
transition overrides this alongside the flag/time keys its own
`resolve_individual!` writes.
"""
censor_after_outcome!(::AbstractClinicalTransition, individual) = nothing

# Reset a non-terminal transition's own flag/time pair when the recorded time
# falls after the case's outcome. An event that never occurred has `time ==
# Inf`, which is never after a finite outcome, so this is a no-op for it.
# An event timed from the state that became the outcome is kept, as waning is
# after a terminal recovery. A terminal state that lost the race to an earlier
# outcome did not become the outcome, and events timed from it are censored.
# `from` may be spelled with or without the `_time` suffix. A callable `from`
# matches no state, and its event stays censored.
function _timed_from_outcome(individual, from::Symbol)
    outcome = get(individual.state, :outcome, nothing)
    outcome isa Symbol || return false
    return _resolved_key(from) === _resolved_key(outcome)
end
_timed_from_outcome(individual, from) = false

# With the resolved key of `from` already in hand.
function _timed_from_outcome(individual, ::Symbol, key::Symbol)
    outcome = get(individual.state, :outcome, nothing)
    outcome isa Symbol || return false
    return key === _resolved_key(outcome)
end
_timed_from_outcome(individual, from, ::Nothing) = _timed_from_outcome(individual, from)

function _censor_event!(
        individual, flag_key::Symbol, time_key::Symbol, from, from_key = nothing
    )
    individual.state[time_key] > individual.state[:outcome_time] || return nothing
    _timed_from_outcome(individual, from, from_key) && return nothing
    individual.state[flag_key] = false
    individual.state[time_key] = Inf
    return nothing
end

# ── Evaluating ──────────────────────────────────────────────────────
#
# The reverse of reading a delay or probability with `sample_value`: given a
# resolved outcome, the log-density of having drawn it. A `Function` delay has no
# density family to evaluate, so it is rejected rather than silently ignored.
_delay_loglik(d::Distribution, dt) = logpdf(d, dt)
_delay_loglik(x::Real, dt) = isapprox(dt, x) ? 0.0 : -Inf
function _delay_loglik(f, dt)
    throw(
        ArgumentError(
            "a `Function` delay has no density to evaluate; " *
                "`progression_loglik` needs a `Distribution` (or a fixed `Real`) " *
                "for every delay it evaluates"
        )
    )
end

# A `Conditional` delay is resolved to its distribution for this individual
# before evaluating. Every other delay can be evaluated as it is.
_resolved_delay(c::Conditional, ind) = resolve(c, ind)
_resolved_delay(delay, ind) = delay
_delay_loglik(delay, dt, ind) = _delay_loglik(_resolved_delay(delay, ind), dt)

# Used only to evaluate a `probability` gate: it deliberately implements no
# generation methods, so a callable that actually draws from its `rng`
# argument (rather than merely accepting it, as every deterministic
# per-individual gate does) fails loudly here instead of drawing a fresh,
# uncontrolled value and silently caching it on the individual.
struct _NoRandRNG <: Random.AbstractRNG end

# One bucket of a shared draw: the transition is selected when `lo <= u < hi`.
# Returning 0.0/1.0 (rather than deciding directly) keeps this a `probability`
# callable like any other, so it composes with `_transition_selected`'s own
# `rand(rng) < p` unchanged — that draw is now deterministic, since `u` alone
# decided the outcome. A type rather than a closure, so the likelihood can read
# the bucket's width: the probability the shared draw selects it, which a run's
# 0 or 1 hides.
struct _ExclusiveGate{T <: Real}
    key::Symbol
    lo::T
    hi::T
    total::T
    owns_shortfall::Bool   # the one bucket that holds the group's shortfall
end
function (g::_ExclusiveGate)(rng, ind)
    u = get!(() -> rand(rng), ind.state, g.key)
    return (g.lo <= u < g.hi) ? 1.0 : 0.0
end

# A gate's own probability. `probability` resolves with `_NoRandRNG()`: a
# callable gate is expected to be a deterministic function of the individual
# (as every built-in and documented example is), not of the RNG draw that also
# consumes it during simulation; one that does draw is rejected rather than
# evaluated with an arbitrary, non-reproducible value.
function _probability_value(probability, ind)
    return try
        sample_value(probability, _NoRandRNG(), ind)
    catch e
        e isa MethodError && parentmodule(e.f) === Random || rethrow()
        throw(
            ArgumentError(
                "a `probability` callable drew from its `rng` argument while being " *
                    "evaluated; `progression_loglik` needs `probability` to be a " *
                    "deterministic function of the individual alone. A callable " *
                    "gate has to replay from the individual alone; evaluate " *
                    "simulated individuals, not hand-built ones, with one that " *
                    "reads state a simulation wrote"
            )
        )
    end
end

# The log-likelihood contribution of a probability gate, given whether it
# passed.
function _probability_loglik(probability, passed, ind)
    p = _probability_value(probability, ind)
    return passed ? log(p) : log1p(-p)
end

"""
    transition_term(probability, delay, individual, anchor, occurred; censor = infection_aborted_time(individual))

The log-probability that a step happened or did not happen to a case, for use
inside [`transition_loglik`](@ref EpiBranch.transition_loglik); when it
happened, add the log-density of its delay.

Use it rather than reading `probability` directly. It gives the right answer
in two cases a custom step would otherwise get wrong: outcomes split with
[`exclusive_probabilities`](@ref), which contribute the probability of the
outcome the case drew, and steps undone because the infection was stopped
early (for example by post-exposure prophylaxis), which count as not yet
having happened by the time the infection was stopped
([`infection_aborted_time`](@ref EpiBranch.infection_aborted_time)). A step
that does not end the case passes its own `censor`, which also covers the
case's outcome time, so an event that had not happened by the time the case
died or recovered counts as censored there too.
"""
function transition_term(probability, delay, ind, anchor, occurred; censor = infection_aborted_time(ind))
    occurred && return _probability_loglik(probability, true, ind)
    isinf(censor) && return _probability_loglik(probability, false, ind)
    return _censored_loglik(probability, delay, ind, anchor, censor)
end

# A transition an abort undid (or a non-terminal one the outcome overtook):
# `_resolve_before_abort!`/`censor_after_outcome!` restored its flag and
# cleared its time, so what the individual records is that the transition
# would have taken effect at or after `censor`. Its contribution is the
# probability of exactly that — the gate failing, or the gate passing and the
# delay landing no earlier than `censor` — rather than reading it as a gate
# that failed.
function _censored_loglik(probability, delay, ind, anchor, censor)
    p = _probability_value(probability, ind)
    elapsed = censor - anchor
    d = _resolved_delay(delay, ind)
    isone(p) && return _delay_logccdf(d, elapsed)
    return log1p(-p * _delay_cdf(d, elapsed))
end

# A shared draw decides the group once, so the censored term reads the draw
# rather than the gate's own 0 or 1: the bucket it selected keeps its width and
# censors its delay at `censor`, and a bucket it passed over says what it says
# in any other case.
function _censored_loglik(g::_ExclusiveGate, delay, ind, anchor, censor)
    _exclusive_selected(g, ind) || return _probability_loglik(g, false, ind)
    return log(g.hi - g.lo) + _delay_logccdf(_resolved_delay(delay, ind), censor - anchor)
end

_delay_cdf(d::Distribution, t) = cdf(d, t)
_delay_cdf(x::Real, t) = x < t ? 1.0 : 0.0
_delay_cdf(f, t) = _delay_loglik(f, t)             # a `Function` delay throws
_delay_logcdf(d::Distribution, t) = logcdf(d, t)
_delay_logcdf(x::Real, t) = x < t ? 0.0 : -Inf
_delay_logcdf(f, t) = _delay_loglik(f, t)
_delay_logccdf(d::Distribution, t) = logccdf(d, t)
_delay_logccdf(x::Real, t) = x < t ? -Inf : 0.0
_delay_logccdf(f, t) = _delay_loglik(f, t)

"""
    transition_loglik(t::AbstractClinicalTransition, individual; followup_end = Inf, truncated = false) -> Float64

The log-likelihood of what a step did to one case: the log-probability that
the step happened (or did not), plus the log-density of its delay when it did.
[`progression_loglik`](@ref) calls it once per step per case. It is `0.0` when
the case never reached the state the step starts from. A step that has not
happened by `followup_end` is treated as censored there, by its survival
probability, rather than by a density; the built-in steps take this keyword.
With `truncated = true`, a step that did happen is evaluated conditionally on
having happened by `followup_end`, as for a case selected into the data by that
event: the density of its delay divided by the probability the delay is at most
`followup_end` minus its start time. [`Recovery`](@ref),
[`Death`](@ref) and terminal [`Transition`](@ref)s compete with other
outcomes, so they ignore it. A custom step needs the keyword only to be used
with `truncated = true`.

Defined for the built-in steps ([`Transition`](@ref), [`Reporting`](@ref),
[`Hospitalisation`](@ref), [`Death`](@ref), [`Recovery`](@ref)). A custom step
used with [`progression_loglik`](@ref) needs its own method that reads back
what its `resolve_individual!` recorded. Its `delay` must be a `Distribution`
or a fixed number, since a function of the individual has no density. To be
used with a finite `followup_end` it must also accept that keyword.
"""
function transition_loglik(t::AbstractClinicalTransition, individual)
    throw(
        ArgumentError(
            "$(nameof(typeof(t))) needs a method for `EpiBranch.transition_loglik` " *
                "evaluating the outcome its `resolve_individual!` writes to " *
                "`individual.state`; see `progression_loglik`"
        )
    )
end

# A fresh state key for each call's shared draw, distinct from every other
# group's. Starts with `_` so `linelist` hides it as bookkeeping; `gensym`
# would do the same job but names its symbol `##exclusive_draw#N`, which
# `linelist` does not recognise as hidden.
const _EXCLUSIVE_DRAW_COUNTER = Threads.Atomic{Int}(0)
function _exclusive_draw_key()
    n = Threads.atomic_add!(_EXCLUSIVE_DRAW_COUNTER, 1)
    return Symbol("_exclusive_draw#", n)
end

"""
    exclusive_probabilities(ps::AbstractVector{<:Real}) -> Vector

Split cases between mutually exclusive outcomes in fixed proportions, for
example exactly 64% die and 36% recover. Returns one value per outcome, to
pass as each outcome's `probability`.

Giving each outcome a plain probability instead draws them independently: with
death at `p` and recovery at `1 - p`, about `p(1 - p)` of cases would qualify
for both (and take whichever comes first) and another `p(1 - p)` for neither,
so the realised case fatality ratio drifts from `p`. With
`exclusive_probabilities`, each case falls into exactly one outcome.

`ps` must be non-negative and sum to at most 1. Any shortfall below 1 is the
probability that none of the outcomes happens; pair it with an unconditional
terminal step, or expect some cases to have no outcome.

Pass each returned value straight to `probability`. Wrapping it in a function
of your own makes it an ordinary 0-or-1 probability, which loses the shared
split in the likelihood; fold any per-case modifier into `ps` instead. Keep
every outcome of the group in the `progression`, since
[`progression_loglik`](@ref) evaluates the group as one event.

# Examples

```julia
death_p, recovered_p = exclusive_probabilities([0.64, 0.36])
progression = [
    Death(delay = LogNormal(2.5, 0.4), probability = death_p),
    Transition(:recovered, from = :onset, delay = LogNormal(2.0, 0.4),
        probability = recovered_p, terminal = true),
]
```
"""
function exclusive_probabilities(ps::AbstractVector{<:Real})
    all(>=(0), ps) || throw(
        ArgumentError(
            "exclusive_probabilities needs non-negative probabilities, got $ps"
        )
    )
    total = sum(ps)
    slack = sqrt(eps(float(total)))
    total <= 1 + slack || throw(
        ArgumentError(
            "exclusive_probabilities needs probabilities summing to at most 1, got $total"
        )
    )
    # A sum that reaches 1 up to its own rounding leaves no shortfall at all.
    shortfall = total < 1 - slack
    key = _exclusive_draw_key()
    bounds = cumsum(ps)
    return [
        _ExclusiveGate(
            key, i == 1 ? zero(total) : bounds[i - 1], bounds[i], total,
            shortfall && i == lastindex(ps)
        )
            for i in eachindex(ps)
    ]
end


# The state keys a transition reads that belong to a group of siblings rather
# than to itself, which an aborted infection's undo therefore keeps. Only a
# shared-draw gate has one, so this asks the transition's own gate — including
# a custom transition's, which keeps it under `probability` as every documented
# one does. A transition holding its gate anywhere else declares its own
# method.
function _shared_draw_keys(t::AbstractClinicalTransition)
    return hasproperty(t, :probability) ? _shared_draw_keys(t.probability) : ()
end
_shared_draw_keys(g::_ExclusiveGate) = (g.key,)
_shared_draw_keys(probability) = ()

# A shared draw is one event, so the bucket it selected holds the whole gate
# term and the siblings it passed over say nothing more. The group's shortfall
# — the probability that it selected none of them, when `sum(ps) < 1` — belongs
# to the group once, so the last bucket is the one that holds it, reading the
# draw a simulation cached.
function _probability_loglik(g::_ExclusiveGate, passed, ind)
    passed && return log(g.hi - g.lo)
    g.owns_shortfall || return 0.0
    return _exclusive_draw(g, ind) >= g.total ? log1p(-g.total) : 0.0
end

# The draw the group shared, which only a simulation can have cached.
function _exclusive_draw(g::_ExclusiveGate, ind)
    u = get(ind.state, g.key, nothing)
    u === nothing && throw(
        ArgumentError(
            "a shared-draw gate needs the draw `resolve_individual!` cached " *
                "under `:$(g.key)`, which this individual does not hold. A " *
                "group whose probabilities leave a shortfall, or one censored " *
                "by an aborted infection, reads that draw, so build the " *
                "individual through a simulation or give the group " *
                "probabilities summing to 1"
        )
    )
    return u
end
_exclusive_selected(g::_ExclusiveGate, ind) = g.lo <= _exclusive_draw(g, ind) < g.hi

"""
    transition_time(rng, individual, start_time, delay; probability = nothing,
                     purpose = :progression)

Draw the time of a clinical event that follows `start_time` (days since the
start of the simulation) by `delay` days, or `nothing` if the event does not
happen. For writing new progression steps.

`delay` is a number, a distribution or a function of the random number
generator and the individual, `(rng, ind) -> ...`. `probability`, if given, is
the chance the event happens (a number or such a function). When the starting
event never happened (`start_time` is not finite) the result is `nothing`.

Each supplied `probability` uses one random draw, even when it is 0 or 1,
and `probability = nothing` uses none. A case whose starting event never
happened uses none either, the anchor being checked first; keep both in mind
if reproducing a run's random numbers matters. The caller records the returned time and decides which
of several terminal events comes first.

`purpose` names this step for [`stream`](@ref EpiBranch.stream): under
[`CommonRandomNumbers`](@ref) its draws then keep their place for this
individual regardless of what else the run draws. The probability gate and
the delay draw use separate streams, `(purpose, :selected)` and `(purpose,
:delay)`: reshaping `probability` alone does not move the delay. Steps
sharing a name share a stream, so give a new built-in step one of its own.
"""
function transition_time(
        rng, individual, start_time, delay; probability = nothing,
        purpose = :progression
    )
    gate_rng = stream(rng, individual.id, (purpose, :selected))
    gate = _gated(probability, individual, purpose, start_time)
    _transition_selected(gate_rng, individual, start_time, gate) || return nothing
    delay_rng = stream(rng, individual.id, (purpose, :delay))
    return start_time + _sample_time(delay, delay_rng, individual)
end

# A vaccine's `disease_efficacy` for the state a step produces lowers that
# step's probability for a person who is immune when it starts. The state is
# the step's `purpose`, so a new built-in step gives its purpose its state's
# name. A person with no such protection, nearly everyone, keeps the
# `probability` as it was, drawn as it was.
struct _GatedProbability{P, T}
    probability::P
    state::Symbol
    anchor::T
end
function (g::_GatedProbability)(rng, ind)
    return sample_value(g.probability, rng, ind) * (1 - _disease_reduction(ind, g.state, g.anchor))
end

function _gated(probability, ind, state, anchor)
    # Asked first because `_disease_reduction` is not inferred to a concrete
    # type, and nearly everyone has no protection to read.
    haskey(ind.state, _DISEASE_PROTECTION_KEY) || return probability
    iszero(_disease_reduction(ind, state, anchor)) && return probability
    probability === nothing && return _GatedProbability(1.0, state, anchor)
    return _GatedProbability(probability, state, anchor)
end
function _gated(probability::_ExclusiveGate, ind, state, anchor)
    haskey(ind.state, _DISEASE_PROTECTION_KEY) || return probability
    iszero(_disease_reduction(ind, state, anchor)) && return probability
    throw(
        ArgumentError(
            "a vaccine's `disease_efficacy` for `:$state` cannot be combined with " *
                "`exclusive_probabilities`, whose shared draw fixes the outcome; give " *
                "the step an ordinary `probability`"
        )
    )
end

function _transition_selected(rng, individual, start_time, probability)
    isfinite(start_time) || return false
    probability === nothing && return true
    p = sample_value(probability, rng, individual)
    return _draw_below(rng, p)
end

# The state-dict key a `from` name resolves to: `:onset` names the state
# and resolves to its `:onset_time` key, while `:onset_time` (the key
# itself, kept for backward compatibility) resolves to itself. It is not inlined,
# because the optimiser would otherwise bypass the `inactive` rule of the
# Enzyme extension.
Base.@assume_effects :foldable @noinline _resolved_key(s::Symbol) = endswith(String(s), "_time") ? s : Symbol(s, :_time)

# `_resolved_key` of a `from` given as a name, `nothing` for a callable. The key
# depends only on `from`, so the object that holds `from` builds it once.
_from_key(from::Symbol) = _resolved_key(from)
_from_key(from) = nothing

# The key a transition's `required_fields` demands of its `from` anchor.
# `:infection` is always available (the individual's own `infection_time`
# field), so it demands nothing. Every other symbol demands its resolved
# key: present already when `from` names an attribute-produced state
# (`:onset_time`), or once the start-up validator has primed a probe
# individual with every transition's own `initialise_individual!` (see
# `_transition_probe` in simulation.jl) when `from` names another
# transition's output instead.
_from_required(s::Symbol) = s === :infection ? Symbol[] : [_resolved_key(s)]
_from_required(_) = Symbol[]

"""
    _finalise_terminal!(individual, transitions)

After all `resolve_individual!`s have run, collect terminal candidates
across all terminal transitions and set `:outcome` and `:outcome_time`
to the earliest. It also records the winner under its own state and
`<label>_time` keys. If no terminal transition occurs, none of them is set.

Once the outcome is set, and only if it ends the clinical course
([`ends_clinical_course`](@ref)), [`censor_after_outcome!`](@ref
EpiBranch.censor_after_outcome!) runs on every non-terminal transition: a
non-terminal event recorded after such an outcome describes something that
could not have happened to this individual.
"""
function _finalise_terminal!(individual, transitions)
    best_time, best_label, best_time_key, has_any, ends_course = _earliest_terminal(
        transitions, individual, (Inf, :none, nothing, false, false)
    )
    if has_any
        individual.state[:outcome_time] = best_time
        individual.state[:outcome] = best_label
        individual.state[:outcome_ends_course] = ends_course
        # The winning outcome's own state and `*_time` key, as a terminal
        # `Transition` writes them, so an infectious window listing the state
        # in `until` closes there. A losing candidate writes nothing, and a
        # winning `Transition`, which has written both already, gives no key.
        if best_time_key !== nothing
            individual.state[best_label] = true
            individual.state[best_time_key] = best_time
        end
        ends_course && _each(transitions) do t
            is_terminal(t) || censor_after_outcome!(t, individual)
            return nothing
        end
    end
    return nothing
end

# The earliest terminal event over `transitions`, folded through `best`, the
# `(time, label, time_key, found, ends_course)` so far. A `Tuple` is walked by
# recursion, as in `_each`.
@inline function _earlier_terminal(t, individual, best)
    is_terminal(t) || return best
    ev = terminal_event(t, individual)
    ev === nothing && return best
    time, label = ev
    time < best[1] || return best
    return (time, label, _terminal_time_key(t, label), true, ends_clinical_course(t))
end

# The `*_time` key `_finalise_terminal!` records a winning outcome under, or
# `nothing` for a transition that records its own when it resolves. Built-in
# transitions know theirs; building one from the label interns a new `Symbol`,
# which is slow enough to show on every case, so it is only the fallback.
_terminal_time_key(t, label) = Symbol(label, :_time)
_earliest_terminal(::Tuple{}, individual, best) = best
@inline function _earliest_terminal(transitions::Tuple, individual, best)
    return _earliest_terminal(
        Base.tail(transitions), individual,
        _earlier_terminal(first(transitions), individual, best)
    )
end
function _earliest_terminal(transitions, individual, best)
    for t in transitions
        best = _earlier_terminal(t, individual, best)
    end
    return best
end
