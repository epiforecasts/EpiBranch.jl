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

"""
    EpiBranch.REMOVAL_STRETCHES_KEY

The key `set_isolated!` records a removal's history under, and the name of the
column of merged removal stretches that [`layer_host_times`](@ref
EpiBranch.layer_host_times) gives an [`InfectionLayer`](@ref)'s `host_times`. The
pairwise likelihood reads removals from this column: a layer without it is evaluated
as if nobody were ever removed. A component that removes a host through a path
of its own records under its own key instead, and names it from
[`removal_gap_host_times`](@ref EpiBranch.removal_gap_host_times).
"""
const REMOVAL_STRETCHES_KEY = :_removal_stretches

# Isolation reads its own removals to keep its route coverage separate from
# that of quarantine when the two interventions are combined.
const ISOLATION_STRETCHES_KEY = :_isolation_stretches

"""
    EpiBranch.LEAKY_REMOVAL_STRETCHES_KEY

The key a removal that only blocks a fraction of the hazard (see
[`removal_block_probability`](@ref EpiBranch.removal_block_probability)) records
its stretches under, apart from [`REMOVAL_STRETCHES_KEY`](@ref
EpiBranch.REMOVAL_STRETCHES_KEY)'s complete ones, so a likelihood never mistakes
one for the other. `Isolation` writes here for itself when leaky, and
[`layer_host_times`](@ref EpiBranch.layer_host_times) gives the column to the
layer under this name.
"""
const LEAKY_REMOVAL_STRETCHES_KEY = :_leaky_removal_stretches

const _NO_STRETCHES = Tuple{Float64, Float64}[]

# Element type of the handle-tracked entry vector below, concrete in
# whatever type its entries were last pushed at, rather than `Any`, so a
# `set_isolated!` call pushes one inline tuple instead of boxing it. A later
# call on the same individual can promote to a wider type than an earlier one
# did (an AD dual isolation time following a plain `Float64` one, say);
# `_push_removal_entry!` widens the whole vector to match rather than
# letting the push narrow the new entry back down.
#
# A `set_isolated!` entry is a `record_removal!` one with two more columns:
# `isolation_span` (whether it feeds the isolation-span fold `isolation_time`
# and `isolation_release_time` read) and `unrecorded` (its detection status
# within that fold). A plain `record_removal!` entry stores `false` in both,
# because it plays no part in the isolation span. Keeping every entry in one
# vector, keyed by handle, means a revise or withdraw never has to keep two
# stores in step with each other.
const _RemovalEntry{T} = Tuple{Int, Symbol, T, T, Bool, Bool}

"""Record that a person is isolated from `time` (days) until `release_time`.
Used by interventions that isolate or quarantine people. `release_time` is
required: pass `Inf` for isolation that never ends, so that indefinite
isolation is always a stated choice.

Isolation ends every transmission route unless [`OnRoutes`](@ref) narrows it.
`:isolated` in an `until` instead refers to a
`Transition(:isolated, …)` step in the natural history.

`key` names the [`record_removal!`](@ref EpiBranch.record_removal!) key the
stretch is recorded under, the shared key by default. An intervention can pass
its own key to apply its risk and route coverage only to its own removals.
Removals that block only a fraction of the hazard also need a separate key
to distinguish them from complete removals in the likelihood.

`unrecorded` says whether this particular removal counts as a detection (see
[`is_isolated`](@ref)): `false` (the default) records it, `true` keeps it out
of the line list and of isolation-triggered tracing. [`Isolation`](@ref)
passes whatever its [`records_isolation`](@ref EpiBranch.records_isolation)
says for its own start; a quarantine is always recorded. Where this call
overlaps or touches a removal already standing, whichever of the two starts
earliest decides the combined span's detection status, the same way its own
start and release decide [`isolation_time`](@ref) and
[`isolation_release_time`](@ref)."""
function set_isolated!(
        ind::Individual, time::Real;
        release_time::Real, key::Symbol = REMOVAL_STRETCHES_KEY,
        unrecorded::Bool = false
    )
    _set_isolated!(ind, time; release_time, key, unrecorded)
    return release_time
end

# As `set_isolated!`, but returns the handle the entry was recorded under, so
# a component that isolates or quarantines someone can revise or withdraw
# exactly its own effect later (see `Isolation`'s `reset!` and
# `_reset_traced!`), without disturbing another's record left
# under the same key.
function _set_isolated!(
        ind::Individual{T}, time::Real;
        release_time::Real, key::Symbol = REMOVAL_STRETCHES_KEY,
        unrecorded::Bool = false
    ) where {T}
    S = promote_type(T, typeof(time), typeof(release_time))
    t, rt = convert(S, time), convert(S, release_time)
    handle = _next_removal_handle!(ind)
    _push_qualifying_removal!(ind, handle, key, t, rt; isolation_span = true, unrecorded)
    _refresh_isolation_span!(ind)
    return handle
end

"""
    record_removal!(ind, start, release; key = :_removal_stretches) -> handle

Record that `ind` could not transmit from `start` until `release` (days;
`Inf` if never released), for example while isolated or quarantined. Returns a
handle identifying this entry, or `nothing` if `start` and `release` describe
no removal at all (`start` not finite, or `release` not after it). Pass the
handle to [`revise_removal!`](@ref EpiBranch.revise_removal!) or
[`withdraw_removal!`](@ref EpiBranch.withdraw_removal!) to change or undo
exactly this entry later, leaving every other entry recorded under `key`
untouched, whatever it overlaps. [`Isolation`](@ref) records under
`:_isolation_stretches`. Quarantine and callers that give no key use the
default key.

An intervention of your own that removes people in its own way passes its own
`key`, and names it in
[`removal_gap_host_times`](@ref EpiBranch.removal_gap_host_times). The
likelihood then leaves out the same periods of exposure that the simulation
blocked, so that `simulate` and `loglikelihood` agree. Every `key` that ever
records a stretch with a finite `release` here is checked against
[`removal_gap_host_times`](@ref EpiBranch.removal_gap_host_times) when the
infection layer is built, and the likelihood stops with an error for one that
no component names or withdraws.

Each call is its own entry: recording a second stretch under the same `key`
never merges it into the first, whatever their overlap.
[`removal_stretches`](@ref) still reads the merged, non-overlapping view over
every entry recorded under `key`, recomputed whenever one is added, revised
or withdrawn.
"""
function record_removal!(
        ind::Individual{T}, start::Real, release::Real;
        key::Symbol = REMOVAL_STRETCHES_KEY
    ) where {T}
    (isfinite(start) && release > start) || return nothing
    # The stretch keeps the individual's own number type, so that an AD dual
    # isolation time flows through as the time accessors promise.
    S = promote_type(T, typeof(start), typeof(release))
    handle = _next_removal_handle!(ind)
    _push_qualifying_removal!(ind, handle, key, convert(S, start), convert(S, release))
    return handle
end

"""
    revise_removal!(ind, handle; release)

Change the release of the removal [`record_removal!`](@ref) recorded as
`handle` to `release` (days), ending it sooner or letting it run longer.
Does nothing if `handle` no longer names an entry, for example one already
withdrawn. [`removal_stretches`](@ref), [`isolation_time`](@ref) and
[`isolation_release_time`](@ref) reflect the change immediately, recomputed
from every entry that still stands. A `release` at or before the entry's own
start leaves it out of `removal_stretches` altogether, as a zero-length
removal already does; one strictly before the start leaves it out of the
isolation span too, as though withdrawn, rather than isolating for negative
time.

For extension authors: a policy that can shorten or lengthen a removal
already recorded, such as a negative test ending a quarantine early, revises
it directly here, rather than finding and re-combining whatever else was
recorded alongside it. [`set_isolated!`](@ref) records an entry the same
way but returns `release_time` instead of the handle. Only built-in
components of the package itself can revise or withdraw an entry it
recorded this way, because they keep the handle under a key of their own
(see the `:_isolation_handle` key in [`Isolation`](@ref)).
"""
function revise_removal!(ind::Individual, handle; release::Real)
    entries = get(ind.state, :_removal_entries, nothing)
    i = _find_removal_entry(entries, handle)
    i === nothing && return nothing
    h, key, start, _, isolation_span, unrecorded = entries[i]
    S = promote_type(typeof(start), typeof(release))
    new_entries = _widen_removal_entries(entries, S)
    new_entries[i] = (h, key, start, convert(S, release), isolation_span, unrecorded)
    ind.state[:_removal_entries] = new_entries
    _recompute_removal_cache!(ind, key)
    isolation_span && _refresh_isolation_span!(ind)
    return nothing
end

"""
    withdraw_removal!(ind, handle)

Undo the removal [`record_removal!`](@ref) recorded as `handle`, as though
it had never been recorded. Does nothing if `handle` no longer names an
entry. [`removal_stretches`](@ref), [`isolation_time`](@ref) and
[`isolation_release_time`](@ref) reflect the withdrawal immediately,
recomputed from whatever else still stands.

For extension authors: [`Scheduled`](@ref)'s own reset calls this to undo an
isolation or quarantine that falls outside its window; a policy that cancels
a removal outright calls it too. A policy that wants the same for its own
`set_isolated!` call cannot reach this: [`set_isolated!`](@ref) returns
`release_time` rather than the handle it recorded. An entry it made can
only be withdrawn wholesale, with [`clear_isolated!`](@ref).
"""
function withdraw_removal!(ind::Individual, handle)
    entries = get(ind.state, :_removal_entries, nothing)
    i = _find_removal_entry(entries, handle)
    i === nothing && return nothing
    key, isolation_span = entries[i][2], entries[i][5]
    new_entries = copy(entries)
    deleteat!(new_entries, i)
    ind.state[:_removal_entries] = new_entries
    _recompute_removal_cache!(ind, key)
    isolation_span && _refresh_isolation_span!(ind)
    return nothing
end

# A handle unique to `ind`, identifying one entry in `:_removal_entries` so
# `revise_removal!`/`withdraw_removal!` can find it again.
function _next_removal_handle!(ind::Individual)
    n = get(ind.state, :_removal_handle_counter, 0)::Int + 1
    ind.state[:_removal_handle_counter] = n
    return n
end

_find_removal_entry(entries::Nothing, handle) = nothing
_find_removal_entry(entries, handle) = findfirst(e -> e[1] == handle, entries)

# A copy of `old`, widened to the type promoted from its own element type
# and `S` (an AD dual release following a plain `Float64` one, say), so that
# neither the push in `_push_removal_entry!` nor the `setindex!` in
# `revise_removal!` narrows the new entry back down to fit. `old` already at `S`,
# the common case, takes the plain `copy` the generic conversion below would
# reach the same place by, more slowly.
_widen_removal_entries(old::Vector{_RemovalEntry{S}}, ::Type{S}) where {S} = copy(old)
function _widen_removal_entries(old::Vector{_RemovalEntry{T}}, ::Type{S}) where {T, S}
    return Vector{_RemovalEntry{promote_type(T, S)}}(old)
end

# Every stretch ever recorded under any key, as `(handle, key, start,
# release, isolation_span, unrecorded)`, each entry kept for as long as it
# stands: the unmerged source `removal_stretches`' per-key cache below is
# recomputed from, so that `withdraw_removal!` can drop exactly one without
# disturbing another entry a `_merge_stretches!` once folded it together
# with. `isolation_span` and `unrecorded` matter only to an entry
# `_set_isolated!` made; a plain `record_removal!` entry stores `false` in
# both, so `_fold_isolation_span` leaves it out of the isolation span.
function _push_removal_entry!(
        ind::Individual, handle::Int, key::Symbol, start::S, release::S,
        isolation_span::Bool, unrecorded::Bool
    ) where {S}
    old = get(ind.state, :_removal_entries, nothing)
    entry = (handle, key, start, release, isolation_span, unrecorded)
    # Grown in place when the type already matches. Anything that keeps a
    # shallow copy of `ind.state` across a push (`InfectionEpisode` archiving
    # a closed episode, `_resolve_before_abort!` snapshotting before an
    # abort) must detach this vector with `_detach_removal_history!` first,
    # or the push reaches back into that copy.
    if old === nothing
        ind.state[:_removal_entries] = _RemovalEntry{S}[entry]
    elseif old isa Vector{_RemovalEntry{S}}
        push!(old, entry)
    else
        ind.state[:_removal_entries] = push!(_widen_removal_entries(old, S), entry)
    end
    return nothing
end

# Record every stretch, qualifying or not, as its own `_removal_entries`
# entry. That way a later `revise_removal!` that lengthens a non-qualifying
# one (a zero-length `set_isolated!` call, say) past its start still has
# something to find and recompute from. A qualifying stretch (start finite,
# release after it) also folds into the merged cache for `key`, the fast way
# `record_removal!` always has, by merging the one new stretch into whatever
# already stands rather than recomputing the whole cache from every entry
# (`revise_removal!` and `withdraw_removal!` do that instead, since they
# must also account for another entry changing or disappearing). A
# non-qualifying call leaves that cache untouched; `isolation_time` is the
# only place it is seen until a revision makes it qualify. `isolation_span`
# and `unrecorded` are `_set_isolated!`'s to pass; a plain `record_removal!`
# call leaves both `false`.
function _push_qualifying_removal!(
        ind::Individual, handle::Int, key::Symbol, start, release;
        isolation_span::Bool = false, unrecorded::Bool = false
    )
    _push_removal_entry!(ind, handle, key, start, release, isolation_span, unrecorded)
    (isfinite(start) && release > start) || return nothing
    old = get(ind.state, key, nothing)
    ind.state[key] = old === nothing ? [(start, release)] : _with_stretch(old, (start, release))
    # Only a stretch that releases its host needs a named key: one that never
    # does closes the infectious window instead (see `infectious_removal_time`),
    # which the likelihood already reads with no key of its own.
    isfinite(release) && _note_lapsing_removal_key!(ind, key)
    return nothing
end

# Rebuild `key`'s merged cache from scratch, from every entry still recorded
# under it: the only way to drop or revise one entry without assuming which
# other it was folded together with. Rare, called only by `revise_removal!`
# and `withdraw_removal!`, never by the fast path a plain `record_removal!`
# call takes, so it need not keep the specialised `Vector{Tuple{T,T}}` type
# that path does for `removal_stretches`' fast reader; one that wants it
# falls back to its own slower, generic path.
function _recompute_removal_cache!(ind::Individual, key::Symbol)
    entries = get(ind.state, :_removal_entries, nothing)
    pairs = Any[]
    lapses = false
    if entries !== nothing
        for (_, k, s, r, _, _) in entries
            k === key || continue
            # The same qualifying condition `_push_qualifying_removal!` applies
            # on the fast path: a revise that leaves a release at or before its
            # own start describes no removal at all, so it drops out here too
            # rather than leaving an inverted interval behind.
            (isfinite(s) && r > s) || continue
            push!(pairs, (s, r))
            isfinite(r) && (lapses = true)
        end
    end
    if isempty(pairs)
        delete!(ind.state, key)
    else
        sort!(pairs; by = first)
        ind.state[key] = _merge_stretches!(pairs)
    end
    lapses && _note_lapsing_removal_key!(ind, key)
    return nothing
end

# Breaks the sharing `copy(ind.state)` otherwise leaves between a reinfected
# `ind`'s own removal history and the episode `InfectionEpisode` just
# archived: `_push_removal_entry!` grows its vector in place, so without this
# a later isolation on `ind` would reach back and rewrite the closed
# episode's. Runs once per reinfection, rather than on every push.
function _detach_removal_history!(state::IndividualState)
    haskey(state, :_removal_entries) &&
        (state[:_removal_entries] = copy(state[:_removal_entries]))
    return state
end

# Drop every stretch entry filed under `key`, as though none had ever been
# recorded. Used by `clear_isolated!`, so that a fresh removal recorded under
# the same key later starts from nothing rather than resurrecting what a full
# reset undid.
function _withdraw_all_removals!(ind::Individual, key::Symbol)
    entries = get(ind.state, :_removal_entries, nothing)
    entries === nothing && return nothing
    any(e -> e[2] === key, entries) || return nothing
    ind.state[:_removal_entries] = filter(e -> e[2] !== key, entries)
    delete!(ind.state, key)
    return nothing
end

# The isolation span's current group, folded from every `:_removal_entries`
# entry with `isolation_span` set (a plain `record_removal!` entry carries
# `false` there and plays no part): sorted by start, merged into disjoint
# groups the way `_merge_stretches!` merges stretches, with the
# earliest-starting entry of a group deciding whether the whole group is
# recorded (so a later isolation or quarantine landing on a standing one does
# not turn it into a detection by asking its own eligibility about a start
# the earliest entry of the group already settled). The last group, with
# the greatest start, is the current isolation; an earlier, disjoint one is
# history `removal_stretches` still holds, but no longer the removal in
# force. An entry whose release has been revised to before its own start is
# left out, as though withdrawn: a zero-length span still isolates for an
# instant, but an inverted one isolates for none at all. `nothing` if no
# entry remains.
function _fold_isolation_span(entries)
    found = false
    cur_start = cur_release = cur_unrecorded = nothing
    spans = nothing
    for e in entries
        (e[5] && e[4] >= e[3]) || continue
        if !found
            found = true
            cur_start, cur_release, cur_unrecorded = e[3], e[4], e[6]
        elseif spans === nothing
            spans = [(cur_start, cur_release, cur_unrecorded), (e[3], e[4], e[6])]
        else
            push!(spans, (e[3], e[4], e[6]))
        end
    end
    found || return nothing
    spans === nothing && return (cur_start, cur_release, cur_unrecorded)
    sort!(spans; by = first)
    cur_start, cur_release, cur_unrecorded = spans[1]
    for (s, r, u) in @view spans[2:end]
        if s <= cur_release
            cur_release = max(cur_release, r)
        else
            cur_start, cur_release, cur_unrecorded = s, r, u
        end
    end
    return (cur_start, cur_release, cur_unrecorded)
end

# Recompute `:isolated`, `:isolation_time`, `:isolation_release_time` and
# `:_isolation_unrecorded` from every surviving isolation span entry.
function _refresh_isolation_span!(ind::Individual{T}) where {T}
    # Entries may be wider than `T` (an AD dual isolation time, say), so read
    # them untyped rather than asserting `ind`'s own element type here.
    entries = get(ind.state, :_removal_entries, ())
    span = _fold_isolation_span(entries)
    start, release, unrecorded = something(span, (T(Inf), T(Inf), false))
    ind.state[:isolated] = span !== nothing
    ind.state[:isolation_time] = start
    ind.state[:isolation_release_time] = release
    if unrecorded
        ind.state[:_isolation_unrecorded] = true
    else
        delete!(ind.state, :_isolation_unrecorded)
    end
    return nothing
end

# The isolation span as it would read with `handle`'s own entry left out,
# without touching `ind`'s real state: what the line list reports for an
# uninfected contact in place of a self-isolation `Isolation` based on a
# provisional onset that never happened, because nothing ever calls `reset!`
# to withdraw that entry for a contact nobody schedules or rations.
# `nothing` if nothing would stand without it.
function _isolation_span_excluding(ind::Individual, handle)
    entries = get(ind.state, :_removal_entries, nothing)
    entries === nothing && return nothing
    i = _find_removal_entry(entries, handle)
    i === nothing && return _fold_isolation_span(entries)
    others = copy(entries)
    deleteat!(others, i)
    return _fold_isolation_span(others)
end

# The keys under which `ind` has had at least one releasing stretch recorded,
# noted here so the likelihood can later tell a key nobody named from one
# that simply never lapsed (see `removal_gap_host_times_withdrawn`).
function _note_lapsing_removal_key!(ind::Individual, key::Symbol)
    noted = get(ind.state, :_lapsing_removal_keys, ())::Tuple{Vararg{Symbol}}
    key in noted || (ind.state[:_lapsing_removal_keys] = (noted..., key))
    return nothing
end

# Every key noted by `_note_lapsing_removal_key!` across `state`'s
# individuals, in first-seen order.
function _lapsing_removal_keys(state::SimulationState)
    keys = Symbol[]
    for ind in individuals(state), key in get(ind.state, :_lapsing_removal_keys, ())
        key in keys || push!(keys, key)
    end
    return keys
end

# When a call records at a type wider than the one already in this cache
# (an AD dual release following a plain `Float64` one, say), the cache
# widens to match, rather than narrowing the new stretch down to fit it.
function _with_stretch(old::Vector{Tuple{T, T}}, stretch::Tuple{S, S}) where {T, S}
    P = promote_type(T, S)
    return _merge_stretches!(sort!(push!(Vector{Tuple{P, P}}(old), stretch); by = first))
end
_with_stretch(old, stretch) = merge_stretches(push!(copy(old), stretch))

"""
    merge_stretches(stretches)

Sort `(start, stop)` stretches by start and fold overlapping and touching ones
into disjoint ones, so that no stretch counts twice. Returns a new vector and
leaves `stretches` as it was. The simulator and the likelihood share this merge.
"""
merge_stretches(stretches) = _merge_stretches!(sort(stretches; by = first))

function _merge_stretches!(stretches::AbstractVector)
    n = 0
    for (a, b) in stretches
        if n > 0 && a <= stretches[n][2]
            stretches[n] = (stretches[n][1], max(stretches[n][2], b))
        else
            n += 1
            stretches[n] = (a, b)
        end
    end
    return resize!(stretches, n)
end

"""
    removal_stretches(ind, key = :_removal_stretches)

Periods recorded under `key` during which `ind` was removed from transmission,
such as isolation or quarantine, as sorted, non-overlapping `(start, release)` pairs
in days; a release of `Inf` means permanent removal. Recorded by
[`record_removal!`](@ref EpiBranch.record_removal!).

[`isolation_time`](@ref) and [`isolation_release_time`](@ref) give only the
current isolation. This gives the whole history, which the likelihood needs:
for example a person quarantined, released, and isolated again later. Do not
change the returned vector.
"""
function removal_stretches(ind::Individual, key::Symbol = REMOVAL_STRETCHES_KEY)
    return get(ind.state, key, _NO_STRETCHES)
end

# The earliest removal of this host that never releases it. Such a removal
# closes the infectious window, which is where a likelihood takes it out of
# the exposure, so it is read apart from the stretches that lapse. The merge
# leaves at most one of them.
function permanent_removal_time(ind::Individual, key::Symbol = REMOVAL_STRETCHES_KEY)
    return _permanent_removal_time(removal_stretches(ind, key))
end

# A function barrier: `removal_stretches` reads from the `Any`-valued state.
# The loop is compiled here for the concrete vector type and does not
# dispatch at run time on each step.
function _permanent_removal_time(stretches)
    t = Inf
    for (start, release) in stretches
        isfinite(release) || (t = min(t, start))
    end
    return t
end

"""Undo a person's isolation, reversing [`set_isolated!`](@ref)."""
function clear_isolated!(ind::Individual)
    ind.state[:isolated] = false
    delete!(ind.state, :_isolation_unrecorded)
    ind.state[:isolation_time] = Inf
    ind.state[:isolation_release_time] = Inf
    # Every isolation-span entry (`_set_isolated!`'s) is filed under one of
    # these three keys; removing all three also clears the span.
    _withdraw_all_removals!(ind, REMOVAL_STRETCHES_KEY)
    _withdraw_all_removals!(ind, ISOLATION_STRETCHES_KEY)
    # Leaky isolation's own record, apart from the shared history above; only
    # `Isolation` ever writes it, so clearing it unconditionally is safe.
    _withdraw_all_removals!(ind, LEAKY_REMOVAL_STRETCHES_KEY)
    return nothing
end

# Key for protection recorded through `prevent_symptoms!`, kept apart from the
# per-dose vaccine entries so that withdrawing a dose does not drop it.
const _SYMPTOM_PREVENTED_KEY = :symptom_prevented_from

"""
    symptoms_prevented_time(ind)

Day from which protection against symptoms applies to the person, in days
since the start of the outbreak (`Inf` if nothing protects them): the earliest
of the protection recorded by [`prevent_symptoms!`](@ref
EpiBranch.prevent_symptoms!) and that of any vaccine dose whose
`symptomatic` draw succeeded. Whether it keeps a given case from
developing symptoms depends on when the case would have had onset; see
[`is_asymptomatic`](@ref).
"""
function symptoms_prevented_time(ind::Individual{T}) where {T}
    return _state_real(ind.state, :symptom_protection_from, T(Inf))
end

"""
    prevent_symptoms!(ind, from)

Record that something protects the person against symptoms from day `from`:
a case whose symptom onset would come at or after `from` never develops
symptoms (it counts as [`is_asymptomatic`](@ref) and has no
[`onset_time`](@ref)), as with a vaccine dose with a `symptomatic` disease efficacy. For
intervention authors, such as an antiviral that prevents symptoms: call it
from an intervention hook for any person, whether or not they are infected
yet. If it is called more than once, the earliest `from` counts. Unlike
[`abort_infection!`](@ref EpiBranch.abort_infection!), the infection carries
on, so the person stays infectious.
"""
function prevent_symptoms!(ind::Individual{T}, from::Real) where {T}
    ind.state[_SYMPTOM_PREVENTED_KEY] = min(
        _state_real(ind.state, _SYMPTOM_PREVENTED_KEY, T(Inf)), T(from)
    )
    _refresh_symptom_protection!(ind)
    return nothing
end

# Rebuild the combined entry read by `symptoms_prevented_time` from the
# per-dose entries and the `prevent_symptoms!` entry, and the onset that
# depends on it. Kept as one entry to avoid scanning the state when reading
# symptom status. Called when protection is recorded or withdrawn.
function _refresh_symptom_protection!(ind::Individual{T}) where {T}
    earliest = _state_real(ind.state, _SYMPTOM_PREVENTED_KEY, T(Inf))
    for (key, value) in ind.state
        value isa Real || continue
        startswith(String(key), "symptom_protection_time") || continue
        earliest = min(earliest, T(value))
    end
    if isfinite(earliest)
        ind.state[:symptom_protection_from] = earliest
    else
        delete!(ind.state, :symptom_protection_from)
    end
    _set_onset_from_incubation!(ind)
    return nothing
end

# Whether a vaccine dose keeps this case from developing symptoms: its
# protection has begun by the time the case would have had onset.
function _symptoms_prevented(ind::Individual)
    haskey(ind.state, :symptom_protection_from) || return false
    inc = _state_real(ind.state, :incubation_period, NaN)
    return symptoms_prevented_time(ind) <= ind.infection_time + inc
end
