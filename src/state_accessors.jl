# ── Individual show + state accessors ───────────────────────────────
# Typed read/write helpers over `Individual.state`. Each is a small
# wrapper around `get(ind.state, ..., default)::T` so that the rest of
# the codebase doesn't sprinkle that pattern everywhere.

function Base.show(io::IO, ind::Individual)
    infected_str = is_infected(ind) ? "infected" : "contact-only"
    isolated_str = is_isolated(ind) ? ", isolated" : ""
    return print(
        io,
        "Individual(id=$(ind.id), gen=$(ind.generation), chain=$(ind.chain_id), t=$(round(ind.infection_time, digits = 1)), $(infected_str)$(isolated_str))"
    )
end

"""
    onset_time(ind)

Time of symptom onset, in days since the start of the outbreak (`NaN` if the
person is asymptomatic or has no onset time).

The functions that read a person's information, such as `onset_time`,
[`is_isolated`](@ref) or [`is_infected`](@ref), work on the people in a
simulated outbreak:

```julia
state = simulate(model)
count(is_isolated, individuals(state))                 # number isolated
onsets = [onset_time(i) for i in individuals(state) if is_infected(i)]
```
"""
onset_time(ind::Individual{T}) where {T} =
    _state_real(ind.state, :onset_time, T(NaN))

"""
    incubation_period(ind)

Incubation period: days from infection to symptom onset, or to the time onset
would have happened for a case that stays asymptomatic. `NaN` if no incubation
period was drawn for the person. Useful inside a `generation_time` function that
links a case's generation time to its own incubation period.
"""
function incubation_period(ind::Individual{T}) where {T}
    haskey(ind.state, :incubation_period) &&
        return _state_real(ind.state, :incubation_period, T(NaN))
    return onset_time(ind) - ind.infection_time
end

# The time infectiousness that follows onset is measured from. A case that stays
# asymptomatic has no observed onset but still has the time it would have
# happened. A shared course of infectiousness relative to onset therefore applies
# to it. A case whose symptoms were prevented by vaccination, or whose infection
# was aborted, has no such onset. Its window from onset stays closed.
function _potential_onset_time(ind::Individual{T}) where {T}
    haskey(ind.state, :incubation_period) || return onset_time(ind)
    get(ind.state, :asymptomatic, false)::Bool || return onset_time(ind)
    return ind.infection_time + _state_real(ind.state, :incubation_period, T(NaN))
end

"""
    outcome_time(ind)

Time of the case's outcome, such as recovery or death, in days since the
start of the outbreak: the earliest step of the natural history that ends the
case (see [`Transition`](@ref)). `Inf` if there is none yet, or if the
natural history has no such step.
"""
outcome_time(ind::Individual{T}) where {T} =
    _state_real(ind.state, :outcome_time, T(Inf))

"""Whether the person was isolated in a way that counts as detecting them, so
that tracing and group vaccination start from them and the line list shows
it. An isolation that does not count as a detection (see
[`EpiBranch.records_isolation`](@ref)), such as one after death, still stops
transmission from [`isolation_time`](@ref) but leaves this `false`."""
is_isolated(ind::Individual) = _isolation_in_force(ind) && !_isolation_unrecorded(ind)

"""Time from which isolation or quarantine stops the person transmitting, in
days since the start of the outbreak (`Inf` if never), whether or not it
counts as a detection (see [`is_isolated`](@ref))."""
isolation_time(ind::Individual{T}) where {T} =
    _state_real(ind.state, :isolation_time, T(Inf))

"""Time at which the isolation or quarantine that began at
[`isolation_time`](@ref) ends, in days since the start of the outbreak (`Inf`
if it never does). It is finite when [`Isolation`](@ref) or the
[`Quarantine`](@ref) of [`ContactTracing`](@ref) has a duration, so a
quarantine that ended before the person was later infected does not stop
their own onward transmission. Set by [`set_isolated!`](@ref)."""
isolation_release_time(ind::Individual{T}) where {T} =
    _state_real(ind.state, :isolation_release_time, T(Inf))


# Whether an isolation or quarantine stands on the individual, recorded or not.
# Interventions layering one isolation over another read this.
_isolation_in_force(ind::Individual) = get(ind.state, :isolated, false)::Bool

# Whether the standing isolation removes the case from transmission without
# counting as a detection.
_isolation_unrecorded(ind::Individual) = get(ind.state, :_isolation_unrecorded, false)::Bool

# The time a detection reader sees: the isolation time, or `Inf` for an
# isolation that is not recorded.
function _recorded_isolation_time(ind::Individual{T}) where {T}
    return _isolation_unrecorded(ind) ? T(Inf) : isolation_time(ind)
end

"""
    flag_for_isolation!(individual, time; until = Inf, delay = 0.0)

For extension authors: record that `individual` has been traced and should be
isolated once they show symptoms. [`Isolation`](@ref) then isolates them at
the later of `time` and their onset, plus `delay`. If they isolate themselves
earlier, that time is used instead. A person with no onset is never isolated this way. This
is the hand-over that [`FlagOnly`](@ref) uses, open to a tracer or other
intervention written outside the package. A person flagged more than once keeps the
earliest `time`. `time` may precede the onset, or be given before the onset is
known.

A flag with an `until` isolates only a person whose onset is no later than
`until`; see [`traced_isolation_until`](@ref). Each `(time, until, delay)`
triple is kept. A person flagged more than once is isolated through the earliest
flag whose `until` covers their onset.
"""
function flag_for_isolation!(
        ind::Individual{T}, time::Real; until::Real = Inf, delay::Real = 0.0
    ) where {T}
    ind.state[:_traced_isolation_time] = min(traced_isolation_time(ind), time)
    windows = _isolation_flags(ind)
    # Flags are kept in the individual's own time type, so that reading them
    # needs no dispatch on each one. A value that type cannot hold, such as a
    # dual number on a `Float64` individual, is kept as it is.
    fits = promote_type(typeof(time), typeof(until), typeof(delay), T) === T
    if windows === nothing
        windows = fits ? Tuple{T, T, T}[] : Tuple{Real, Real, Real}[]
        ind.state[:_traced_isolation_windows] = windows
    elseif !fits && windows isa Vector{Tuple{T, T, T}}
        windows = convert(Vector{Tuple{Real, Real, Real}}, windows)
        ind.state[:_traced_isolation_windows] = windows
    end
    push!(windows, (time, until, delay))
    return nothing
end

function _isolation_flags(ind::Individual{T}) where {T}
    return get(ind.state, :_traced_isolation_windows, nothing)::Union{
        Nothing, Vector{Tuple{T, T, T}}, Vector{Tuple{Real, Real, Real}},
    }
end

"""
    traced_isolation_until(individual) -> Float64

For extension authors: the latest `until` given to [`flag_for_isolation!`](@ref)
for `individual`, or `Inf` if there is none.
"""
function traced_isolation_until(ind::Individual{T}) where {T}
    windows = _isolation_flags(ind)
    windows === nothing && return T(Inf)
    return T(maximum(w -> w[2], windows))
end

# The time a person with this onset is isolated through their flags: the
# earliest flag whose `until` covers the onset, held back to the onset and
# then delayed. `Inf` if none does. A time set without `flag_for_isolation!` has no limit.
function _traced_isolation_at(ind::Individual{T}, onset::Real) where {T}
    windows = _isolation_flags(ind)
    windows === nothing && return T(max(traced_isolation_time(ind), onset))
    return _earliest_flag(windows, onset, T)
end
function _earliest_flag(windows, onset, ::Type{T}, not_before = T(-Inf)) where {T}
    best = T(Inf)
    for (time, until, delay) in windows
        onset <= until || continue
        due = T(max(time, onset) + delay)
        due >= not_before && (best = min(best, due))
    end
    return best
end

"""
    traced_isolation_time(individual) -> Float64

For extension authors: the earliest time recorded for `individual` by
[`flag_for_isolation!`](@ref), or `Inf` if they were never flagged. It may
precede their onset; a reader that isolates on symptoms holds it back to the
onset.
"""
function traced_isolation_time(ind::Individual{T}) where {T}
    return _state_real(ind.state, :_traced_isolation_time, T(Inf))
end

# Withdraws a flag recorded by `flag_for_isolation!`.
function _clear_isolation_flag!(ind::Individual)
    delete!(ind.state, :_traced_isolation_time)
    delete!(ind.state, :_traced_isolation_windows)
    delete!(ind.state, :_isolation_flags_weighed)
    delete!(ind.state, :_isolation_refused)
    return nothing
end

"""
    is_ring_hop(individual) -> Bool

For extension authors: whether `individual`, as the `infector` handed to
[`trace_contacts!`](@ref EpiBranch.trace_contacts!), is a case the walk of a
contact-tracing ring is passing through, rather than one settling on its own
account. The walk reaches an already-infected neighbour as a member of the
ring and calls the `trace_contacts!` of every intervention from it. A tracer that
starts a fresh trace from every eligible case reads this to trace from such a
member as a ring member only, as [`ContactTracing`](@ref) does. `false`
outside the walk.
"""
is_ring_hop(ind::Individual) = get(ind.state, :_ring_hop, false)::Bool

"""
    walk_origin(individual) -> Int

The id of the case whose ring walk is running, when `individual` is the
`infector` passed to [`trace_contacts!`](@ref EpiBranch.trace_contacts!).
Outside the walk it is `individual.id`.
"""
walk_origin(ind::Individual) = get(ind.state, :_walk_origin, ind.id)::Int

"""
    walk_hops(individual) -> Int

The number of hops from the root of the ring walk to `individual` while the
walk offers it to [`keep_active`](@ref EpiBranch.keep_active). Outside the
walk it is `0`.
"""
walk_hops(ind::Individual) = get(ind.state, :_walk_hops, 0)::Int

"""Whether the person was found by contact tracing."""
is_traced(ind::Individual) = get(ind.state, :traced, false)::Bool

"""Whether the person was quarantined as a traced contact."""
is_quarantined(ind::Individual) = get(ind.state, :quarantined, false)::Bool

"""Whether the person received the vaccine dose named `dose_label` (by
default, the single dose of a vaccination without a `dose_label`)."""
function is_vaccinated(ind::Individual; dose_label::Symbol = :default)
    return get(ind.state, _vaccinated_key(dose_label), false)::Bool
end

"""Time at which immunity from the vaccine dose named `dose_label` develops,
in days since the start of the outbreak: the vaccination time plus the
effect's delay to immunity (`delay_to_immunity` for [`VaccineEffect`](@ref);
`Inf` if not vaccinated). The simulation compares it with the time a
transition starts to decide whether the dose's
[`disease_efficacy`](@ref disease_efficacy(::Individual, ::Symbol)) applies:
immunity that develops later gives no protection."""
immunity_time(ind::Individual{T}; dose_label::Symbol = :default) where {T} =
    _state_real(ind.state, _immunity_time_key(dose_label), T(Inf))

"""The full-strength leaky protection against infection drawn for this person's
dose named `dose_label`, as it was sampled when the dose was given: the
probability that an exposure is blocked, once immune. It is `0.0` for someone the
dose does not protect (`all_or_nothing_efficacy < 1`). `nothing` if no dose
with that label was recorded, or if its effect is not a [`VaccineEffect`](@ref),
which is what tells a person with no such dose apart from one given a dose of
`leaky_efficacy = 0.0`. [`disease_efficacy`](@ref disease_efficacy(::Individual, ::Symbol)) draws no
such distinction: it returns `0.0` for a person who was never dosed."""
function vaccine_efficacy(ind::Individual; dose_label::Symbol = :default)
    draw = get(ind.state, _vaccine_draw_key(dose_label), nothing)
    draw isa VaccineDraw && return draw.protected * draw.leaky
    draw === nothing && return get(ind.state, _vaccine_efficacy_key(dose_label), nothing)
    return nothing
end

"""
    disease_efficacy(ind::Individual, state::Symbol; dose_label = :default)

The vaccine's reduction, for this person, in the probability of reaching the
progression state `state`, given infection: the entry of the dose's
`disease_efficacy` drawn for them, or 0 if not vaccinated, if the dose does not
protect them, or if the dose has no effect on that state. `dose_label` names the
dose to read, as in [`is_vaccinated`](@ref). The simulation applies it itself to
each transition into `state` once the person is immune; this reads the drawn
value.
"""
function disease_efficacy(ind::Individual, state::Symbol; dose_label::Symbol = :default)
    ladder = get(ind.state, _disease_efficacy_key(dose_label), nothing)
    ladder isa NamedTuple || return 0.0
    return get(ladder, state, 0.0)::Real
end

# Every dose's `disease_efficacy` entry, with the time its immunity begins,
# kept as one entry so that a transition reads it without scanning the state.
# Rebuilt when a dose is recorded or withdrawn.
const _DISEASE_PROTECTION_KEY = :disease_protection
function _refresh_disease_protection!(ind::Individual{T}) where {T}
    doses = Tuple{T, NamedTuple}[]
    for (key, value) in ind.state
        value isa NamedTuple || continue
        name = String(key)
        startswith(name, "disease_efficacy") || continue
        label = length(name) == 16 ? :default : Symbol(name[18:end])
        push!(doses, (_state_real(ind.state, _immunity_time_key(label), T(Inf)), value))
    end
    if isempty(doses)
        delete!(ind.state, _DISEASE_PROTECTION_KEY)
    else
        ind.state[_DISEASE_PROTECTION_KEY] = doses
    end
    return nothing
end

# Reduction in the probability of reaching `state` for a transition starting at
# `anchor`, combining the doses immune by then as independent protections.
# 0 for a person with none, which is nearly everyone.
function _disease_reduction(ind::Individual, state, anchor)
    doses = get(ind.state, _DISEASE_PROTECTION_KEY, nothing)
    doses === nothing && return 0.0
    kept = 1.0
    for (immune_from, ladder) in doses
        immune_from <= anchor || continue
        kept *= 1 - get(ladder, state, 0.0)
    end
    return 1 - kept
end

"""Whether the case never develops symptoms, because it was drawn as
asymptomatic or because protection (a vaccine dose with a `symptomatic` entry
in its `disease_efficacy`,
or [`prevent_symptoms!`](@ref EpiBranch.prevent_symptoms!)) kept it from
developing them."""
function is_asymptomatic(ind::Individual)
    return get(ind.state, :asymptomatic, false)::Bool || _symptoms_prevented(ind)
end

"""
    infection_aborted_time(ind)

Time at which the person's infection was stopped before symptom onset, for
example by post-exposure vaccination, in days since the start of the outbreak
(`Inf` if it was not). Set by
[`abort_infection!`](@ref EpiBranch.abort_infection!).
"""
infection_aborted_time(ind::Individual{T}) where {T} =
    _state_real(ind.state, :infection_aborted_time, T(Inf))

"""
    abort_infection!(ind, time)

Stop the person's infection at `time` (days), before symptom onset, as
post-exposure prophylaxis does; [`RingVaccination`](@ref) uses it for
post-exposure vaccination. For intervention authors: call it from an
intervention once the person has an infection time. If it is called more than
once, the earliest time counts.

In every transmission model the person stays a case but infects nobody from
`time` on, even after the intervention that stopped the infection is no longer
active, and all their transmission routes end then. They have no symptom onset
(`:onset_time` is `NaN`, `:asymptomatic` stays `false`), so nothing that
starts at onset happens. Natural-history steps that would take effect at or
after `time` are undone (see
[`resolve_transitions!`](@ref EpiBranch.resolve_transitions!)).

In a branching process, an intervention acting on contacts before it is
decided whether they are infected (in [`trace_contacts!`](@ref
EpiBranch.trace_contacts!), or in an action it has admitted) sees each
contact's earliest exposure time as its provisional infection time. If the
contact turns out not to be infected, or to be infected only at or after
`time`, the stop has no effect and the onset is restored.

Raises an error unless `time` is after the infection time and, for a person
with an incubation period, before symptom onset.
"""
function abort_infection!(ind::Individual, time::Real)
    ind.infection_time < time || throw(
        ArgumentError(
            "an infection can only be aborted after it starts (infection time " *
                "$(ind.infection_time), abort time $time)"
        )
    )
    incubation = get(ind.state, :asymptomatic, false)::Bool ? NaN :
        _state_real(ind.state, :incubation_period, NaN)
    isnan(incubation) || time < ind.infection_time + incubation || throw(
        ArgumentError(
            "an infection can only be aborted before symptom onset (onset " *
                "$(ind.infection_time + incubation), abort time $time)"
        )
    )
    ind.state[:infection_aborted_time] = min(infection_aborted_time(ind), time)
    _set_onset_from_incubation!(ind)
    return nothing
end

_infection_aborted(ind::Individual) = haskey(ind.state, :infection_aborted_time)

"""Whether the person develops symptoms: they are not asymptomatic and their
infection was not stopped before onset."""
_develops_symptoms(ind::Individual) = !is_asymptomatic(ind) && !_infection_aborted(ind)

"""Whether the case tested positive, as drawn by [`Isolation`](@ref) from its
`test_sensitivity`."""
is_test_positive(ind::Individual) = get(ind.state, :test_positive, false)::Bool

"""Whether the person was infected, as opposed to an exposed contact who
escaped infection."""
is_infected(ind::Individual) = get(ind.state, :infected, true)::Bool

"""
Time from which a person who has been infected can be infected again,
because their immunity has waned, in days since the start of the outbreak
(`Inf`, never, by default). Until then [`EpiBranch.HostImmunity`](@ref)
prevents reinfection. It matters only for a model that exposes people again
after infection through its own [`contacts_of`](@ref); none of the built-in
models does.

Set it with a step in the model's `progression`, timed from the state that
starts waning, for example
`Transition(:susceptible_again, from = :recovered, delay = Exponential(180))`."""
susceptible_again_time(ind::Individual{T}) where {T} =
    _state_real(ind.state, :susceptible_again_time, T(Inf))

"""
    is_settled(state, ind) -> Bool

For intervention authors, in the network and household models: whether
`ind`'s infection is final for this run, and their interventions have been
resolved. A trace that reaches them later is passed on through
[`on_late_trace!`](@ref EpiBranch.on_late_trace!), which can still move what
an intervention did to them. `false` for a person whose infection is still
undecided, and for the case currently being processed (so its own
interventions can still be revised)."""
is_settled(state, ind::Individual) = get(ind.state, :_settled, false)::Bool

"""Which type a person is in a multi-type branching process, as a number
(1 in a single-type model)."""
individual_type(ind::Individual) = get(ind.state, :type, 1)::Int
