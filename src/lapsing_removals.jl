# ── Removals that lapse ──────────────────────────────────────────────
#
# A removal with a release takes its host out of transmission for a stretch and
# hands it back, leaving the host infectious on both sides of it, and a host can
# be removed and handed back more than once. An infectious window holds one
# closing time and cannot reopen, and `infectious_removal_time` therefore
# leaves such removals alone (see `Isolation`): the window runs to the host's
# natural-history close and every stretch comes out of each pair's exposure
# here instead. Cumulative hazards add, so a stretch comes out by evaluating
# the pair's own kernel at its two ends.

"""
    removal_gap_host_times(component) -> Tuple of Symbol

For an intervention that removes a case from transmission for a while and then
releases them (isolation that ends, quarantine that expires): the
`individual.state` keys under which it records those periods.
`infections` adds them to the infection
record's `host_times`, and the likelihood removes each recorded period from
the exposure of everyone the case could have infected. The default is `()`,
for an intervention that never releases anyone.

Both built-in removals record through [`record_removal!`](@ref
EpiBranch.record_removal!): [`Isolation`](@ref) uses the reserved
`:_isolation_stretches` key for perfect isolation with a duration that can end,
and [`ContactTracing`](@ref) uses the quarantine's own key for any
[`Quarantine`](@ref), whatever its duration. A period with no release ends the
exposure where it starts. An intervention of your own names the key it records
under; the value is a vector of `(start, release)` pairs. A wrapper that can
lift the removal part-way through a period, such as a [`Scheduled`](@ref) with
an end time, names none. The infectious period then ends at the first removal
only if that removal never releases. A removal with a release is left out of
the record, and in simulation acts contact by contact instead.
"""
removal_gap_host_times(component) = ()

"""
    removal_block_probability(component) -> Real

The fraction of the hazard `component` blocks over each stretch it names in
[`removal_gap_host_times`](@ref EpiBranch.removal_gap_host_times): `1` (the
default) for a removal that stops transmission outright, such as a quarantine
or perfect isolation, so its stretches are taken out of the exposure entirely.
Below `1` for one that only reduces it, such as leaky isolation's
`1 - post_isolation_transmission`: the likelihood scales the hazard by this
fraction over the stretch instead of excluding it, and adds the log of the
surviving fraction to the hazard of an infection that falls inside one, rather
than treating that infector as ruled out.

Declaring a value below `1` is a promise by the intervention's author, as
[`infection_likelihood_compatible`](@ref) is: nothing checks that the stretches
the component records actually reduce transmission by this much. Two
components naming the same key must agree on this fraction, because the
likelihood cannot tell their stretches apart once merged; give each its own
key otherwise.

[`household_offspring`](@ref) weights each recorded stretch by
this fraction too, when it works out a case's community-infectious
person-time.
"""
removal_block_probability(component) = 1.0

"""
    removal_gap_host_times_withdrawn(component) -> Tuple of Symbol

The keys [`removal_gap_host_times`](@ref) leaves unnamed on purpose, because
`component` can withdraw the removal part-way through a stretch it (or the
intervention it wraps) still records through [`record_removal!`](@ref
EpiBranch.record_removal!) with a release that can lapse. The default is `()`:
most components either name every key they record under or never record one
with a release at all.

Every key a running simulation ever records with a finite release is checked
against the model's `removal_gap_host_times` and this trait when the infection
layer is built; one named by neither raises an error, because nothing would
otherwise say whether leaving it out was deliberate or a forgotten key (see
the extending guide's `removal_gap_host_times` section).
"""
removal_gap_host_times_withdrawn(component) = ()

# The keys every completely-blocking removal in `model` records its stretches
# under (`removal_block_probability` of `1`, the default); a leaky one's are
# kept apart by `_leaky_gap_keys`.
function _removal_gap_keys(model::ModelSpec)
    return unique(
        Symbol[
            key for component in model.interventions
                for key in removal_gap_host_times(component)
                if isone(removal_block_probability(component))
        ]
    )
end

# Every key a leaky removal names, paired with the fraction of hazard that
# still gets through over its stretches (`1 - removal_block_probability`).
# Two components sharing a key must agree on that fraction, because a merged
# stretch could not otherwise say whose it was.
function _leaky_gap_keys(model::ModelSpec)
    pairs = Pair{Symbol, Float64}[]
    for component in model.interventions, key in removal_gap_host_times(component)
        p = removal_block_probability(component)
        isone(p) && continue
        leak = 1.0 - p
        i = findfirst(kv -> first(kv) == key, pairs)
        if i === nothing
            push!(pairs, key => leak)
        elseif pairs[i][2] != leak
            throw(
                ArgumentError(
                    "two components record a leaky removal under the same " *
                        "key ($key) with different surviving fractions " *
                        "($(pairs[i][2]) and $leak); give each its own key"
                )
            )
        end
    end
    return pairs
end

# The keys some component in `model` withdraws on purpose.
function _withdrawn_removal_gap_keys(model::ModelSpec)
    return unique(
        Symbol[
            key for component in model.interventions
                for key in removal_gap_host_times_withdrawn(component)
        ]
    )
end

"""
    validate_removal_gap_keys(state::SimulationState, model::ModelSpec)

Check that every key a simulated `state` recorded a lapsing removal stretch under
is named by some component of `model` (a complete removal or a leaky one) or
withdrawn by one, and throw an `ArgumentError` otherwise: the likelihood would
fit on the whole exposure where the simulation blocked part of it.
[`layer_host_times`](@ref EpiBranch.layer_host_times) calls it.
"""
function validate_removal_gap_keys(state::SimulationState, model::ModelSpec)
    lapsing = _lapsing_removal_keys(state)
    isempty(lapsing) && return nothing
    accounted = union(
        _removal_gap_keys(model),
        first.(_leaky_gap_keys(model)),
        _withdrawn_removal_gap_keys(model)
    )
    unnamed = setdiff(lapsing, accounted)
    isempty(unnamed) ||
        throw(
        ArgumentError(
            "the simulation recorded a releasing removal under $(unnamed), " *
                "which no component names through `removal_gap_host_times`. " *
                "Name the key there, or through `removal_gap_host_times_withdrawn` " *
                "if the component means to leave it out on purpose."
        )
    )
    return nothing
end

# Every removal recorded for `data`'s hosts: `complete`'s stretches exclude
# the hazard outright, `leaky`'s scale it by a surviving fraction instead.
# `nothing` in either when the layer recorded none of that kind. Several
# removals' keys are already merged into one column apiece (see
# `layer_host_times`), a host removed by either being removed.
function _removal_gaps(data)
    times = host_times(data)
    complete = get(times, REMOVAL_STRETCHES_KEY, nothing)
    leaky = get(times, LEAKY_REMOVAL_STRETCHES_KEY, nothing)
    (complete === nothing && leaky === nothing) && return nothing
    return (; complete, leaky)
end

# A leaky stretch, unlike a complete one, carries its own surviving fraction,
# because `layer_host_times` merges every leaky key sharing one into a single
# column and the hot loop needs no further lookup to use it.
const _NO_LEAKY_STRETCHES = Tuple{Float64, Float64, Float64}[]

# A host that never had the key written reads as `missing`, which stands for a
# host no removal reached.
function _host_stretches(gaps, i)
    (gaps === nothing || gaps.complete === nothing) && return _NO_STRETCHES
    return coalesce(gaps.complete[i], _NO_STRETCHES)
end

# A host with no leaky stretch reads as `missing`, standing for a host no
# leaky removal reached.
function _host_leaky_stretches(gaps, i)
    (gaps === nothing || gaps.leaky === nothing) && return _NO_LEAKY_STRETCHES
    return coalesce(gaps.leaky[i], _NO_LEAKY_STRETCHES)
end

# The pair's cumulative hazard over the exposure `[0, stop]`, in elapsed time
# since the infector became infectious, with every stretch it was removed for
# taken out. Cumulative hazards add, so each stretch comes out by evaluating
# the pair's own kernel at its two ends.
#
# Summed as the stretches that survive, never as the whole exposure less the
# gaps: a kernel of bounded support has an infinite cumulative hazard past its
# support, and one infinity less another gives a `NaN` where the head alone is
# the answer.
function _gapped_cumhazard(H, stretches, oi, stop, leaky = _NO_LEAKY_STRETCHES)
    (isempty(stretches) && isempty(leaky)) && return H(stop)
    zero_t = zero(stop)
    total = H(zero_t)
    u = zero_t
    for (a, b) in stretches
        lo = clamp(a - oi, zero_t, stop)
        # A removal that never releases ends the exposure where it starts. The
        # built-in removals close the infectious window there through
        # `infectious_removal_time`, so `stop` has already accounted for it and
        # `lo` is `stop`, which adds nothing; one written outside the package
        # that leaves its window open is still fitted on the exposure it
        # offered rather than on the days it blocked.
        hi = isfinite(b) ? clamp(b - oi, zero_t, stop) : stop
        hi > lo || continue
        total += _leaky_cumhazard(H, leaky, oi, u, lo)
        u = max(u, hi)
    end
    return total + _leaky_cumhazard(H, leaky, oi, u, stop)
end

# `_gapped_cumhazard`'s own trick, one level down: a leaky stretch is kept
# rather than skipped, its hazard scaled by the fraction that survives it
# instead of excluded, because a leak never rules its infector out.
function _leaky_cumhazard(H, leaky, oi, lo, hi)
    isempty(leaky) && return _surviving_cumhazard(H, lo, hi)
    total = _surviving_cumhazard(H, lo, lo)
    u = lo
    for (a, b, leak) in leaky
        la = clamp(a - oi, lo, hi)
        lb = isfinite(b) ? clamp(b - oi, lo, hi) : hi
        lb > la || continue
        total += _surviving_cumhazard(H, u, la)
        total += leak * _surviving_cumhazard(H, la, lb)
        u = max(u, lb)
    end
    return total + _surviving_cumhazard(H, u, hi)
end

# One surviving stretch's share of the exposure. Past the time the pair's
# survival reaches zero the kernel has no mass left, so a stretch beginning
# there contributes nothing, where the difference of two infinities would give
# a `NaN`.
function _surviving_cumhazard(H, lo, hi)
    h_lo = H(lo)
    (hi > lo && isfinite(h_lo)) || return zero(h_lo)
    return H(hi) - h_lo
end

# Whether the infector was removed at `t`, so it cannot be what infected this
# susceptible.
function _removed_at(gaps, i, t)
    for (a, b) in _host_stretches(gaps, i)
        a <= t < b && return true
    end
    return false
end

# The log of the fraction of hazard that still gets through at `t`, for every
# leaky stretch active then: `0` (log of `1`) where none is. Unlike a complete
# removal this never rules the infector out; it only discounts their hazard.
function _leak_log_at(gaps, i, t)
    for (a, b, leak) in _host_leaky_stretches(gaps, i)
        a <= t < b && return log(leak)
    end
    return 0.0
end

"""
    infection_layer_fields(n, infection_time, infectious_time, removal_time, is_index;
        community_end, followup_end, host_times = (;), seeded = nothing)

The per-host fields of an [`InfectionLayer`](@ref) subtype over `n` hosts, as a
tuple in field order after the contact structure: the three time vectors,
`is_index`, `community_end`, `followup_end`, `host_times` and the `seeded` mask (see
[`seeded_hosts`](@ref EpiBranch.seeded_hosts); none seeded for `nothing`).
Every time shares one number type, at least `Float64`, so a constructor can take
integers or AD values.
"""
function infection_layer_fields(
        n, infection_time, infectious_time, removal_time,
        is_index; community_end, followup_end, host_times = (;), seeded = nothing
    )
    host_times isa NamedTuple ||
        throw(ArgumentError("host_times must be a named tuple of per-host vectors"))
    all(
        length(v) == n
            for v in (
                infection_time, infectious_time, removal_time, is_index,
                values(host_times)...,
            )
    ) ||
        throw(
        ArgumentError(
            "the contact structure and the per-host vectors must " *
                "cover the same hosts"
        )
    )
    T = promote_type(
        eltype(infection_time), eltype(infectious_time),
        eltype(removal_time), typeof(community_end), typeof(followup_end),
        map(
            v -> nonmissingtype(eltype(v)),
            filter(_numeric_host_times, values(host_times))
        )..., Float64
    )
    return (
        Vector{T}(infection_time), Vector{T}(infectious_time),
        Vector{T}(removal_time), Vector{Bool}(is_index), T(community_end), T(followup_end),
        map(v -> _host_time_column(v, T), host_times), _seeded_mask(seeded, n),
    )
end

# A per-host column of numbers shares the layer's time type, so that an AD value
# threads through it. One holding anything else, such as the stretches a removal
# recorded, is taken as it stands.
_numeric_host_times(v) = nonmissingtype(eltype(v)) <: Real
function _host_time_column(v, ::Type{T}) where {T}
    _numeric_host_times(v) || return v
    return Vector{Missing <: eltype(v) ? Union{Missing, T} : T}(v)
end

# The named per-host times of a simulated `state`, read from each individual's
# state under the given keys, `missing` where a host has none. A key no
# individual holds gives an all-`missing` column, because a run in which a policy
# never triggered still has to be evaluated.
function _host_time_columns(state::SimulationState, keys)
    names = Tuple(Symbol(key) for key in keys)
    columns = map(names) do key
        [get(ind.state, key, missing) for ind in individuals(state)]
    end
    return NamedTuple{names}(columns)
end

"""
    infections(state, model::ModelSpec; followup_end = Inf, host_times = (), kwargs...)
    infections(state, process; kwargs...)

Read an outbreak simulated from `model` into the [`InfectionLayer`](@ref) its
likelihood evaluates: who was infected when, the start and end of each
infectious period, and the index cases. There is one method per process:

| Process | Record |
|---|---|
| [`NetworkProcess`](@ref) | [`NetworkInfections`](@ref) |
| [`HouseholdProcess`](@ref) | [`HouseholdInfections`](@ref) |
| [`HomogeneousProcess`](@ref), [`MixingProcess`](@ref) | [`MassActionInfections`](@ref) |
| [`RoutedNetwork`](@ref) | [`RoutedInfections`](@ref) |

The infectious periods are the ones the simulation used, as described for
[`InfectionLayer`](@ref). The event times that the interventions of the model need (see
[`susceptibility_host_times`](@ref)), such as a vaccinee's `:immunity_time`, are
recorded as well, and `loglikelihood` applies interventions that change
susceptibility from them. Any other effect on transmission must be built into
the kernel passed to the likelihood. A bare process is accepted too, with no
interventions.

`host_times` names further per-person event times to record, such as
`(:onset_time,)`, read from each person's state (`missing` where a person has
none), for a [`PairKernel`](@ref) to use. `followup_end` evaluates the
outbreak as if observation had stopped then. The network, household and routed
network methods also take `community_end`, the time community introductions
stop (default from the process). The routed network method does not take
`host_times`. A structure written outside the package extends `infections` with
one method for its own process.
"""
function infections end

function infections(state::SimulationState, process::TransmissionModel; kwargs...)
    return infections(state, ModelSpec(process); kwargs...)
end

function infections(::SimulationState, model::ModelSpec; kwargs...)
    throw(
        ArgumentError(
            "no infection record is defined for a $(nameof(typeof(model.process))) model; " *
                "add a method of `infections` for it"
        )
    )
end

"""
    infection_layer_columns(state::SimulationState, model::ModelSpec)

The per-host columns of an [`InfectionLayer`](@ref) read out of a `state`
simulated from `model`, as a named tuple of `infection_time`, `infectious_time`,
`removal_time` and `is_index`. The process runs one Sellke race with a window
that opens at a `from` state and closes at `until` states, which it gives through
[`process_window`](@ref EpiBranch.process_window) (the fields `from` and `until`
for a [`FixedPopulationProcess`](@ref EpiBranch.FixedPopulationProcess)). Each
window is the one the race used, closed by the model's interventions as well,
which makes the `simulate → loglikelihood` round trip exact. Hosts never infected
have `NaN` times and an infinite removal time.
"""
function infection_layer_columns(state::SimulationState, model::ModelSpec)
    process_from, until = process_window(model.process)
    from = something(process_from, infectious_from(model.progression))
    window = shorthand_window(from, until)
    n = length(individuals(state))
    infection_time = fill(NaN, n)
    infectious_time = fill(NaN, n)
    removal_time = fill(Inf, n)
    is_index = falses(n)
    for (k, ind) in enumerate(individuals(state))
        get(ind.state, :infected, false) || continue
        infection_time[k] = ind.infection_time
        infectious_time[k] = window_open(ind, window)
        removal_time[k] = window_close(ind, window, model.interventions)
        is_index[k] = get(ind.state, :index, false)
    end
    return (; infection_time, infectious_time, removal_time, is_index)
end

"""
    infection_likelihood_compatible(component) -> Bool

Whether the pairwise likelihood can account for this intervention (or other
model component) from the recorded infectious periods alone: `true` when it
changes transmission only by starting or ending people's infectious periods,
changes a person's susceptibility only through [`susceptibility_components`](@ref
EpiBranch.susceptibility_components), or does not affect infection at all. The
default is `false`, so `loglikelihood(data, model)` refuses a model with an
intervention that has not declared this. A removal that only reduces
transmission, such as leaky isolation, is still compatible when it declares
[`removal_block_probability`](@ref EpiBranch.removal_block_probability) below
`1`; the likelihood scales its stretches' hazard rather than excluding them.
Changes to infectiousness and to the contact interval still need a kernel
that includes them, passed to `pairwise_surv_loglik` directly.

Declaring `true` is a promise by the intervention's author; nothing checks it.
The infection likelihood takes the infection record as given and does not
include the probability of clinical outcomes, of who received interventions,
of people's characteristics, or of observation. Conditioning on the removals
this way is valid only when they depend on the observed history and not on who
infected whom; see [`InfectionLayer`](@ref).
"""
infection_likelihood_compatible(component) = false
infection_likelihood_compatible(::NoAttributes) = true
infection_likelihood_compatible(::ClinicalPresentation) = true
infection_likelihood_compatible(::Union{Demographics, Groups, GroupAttribute, WithinHost}) = true
function infection_likelihood_compatible(components::Union{Tuple, AbstractVector})
    return all(infection_likelihood_compatible, components)
end
infection_likelihood_compatible(::Transition) = true
infection_likelihood_compatible(::Union{Reporting, Hospitalisation, Recovery, Death, Testing}) = true
infection_likelihood_compatible(::Isolation) = true
function infection_likelihood_compatible(ct::_Tracing)
    return infection_likelihood_compatible(ct.action)
end
function infection_likelihood_compatible(o::OnRoutes)
    return infection_likelihood_compatible(o.intervention)
end
infection_likelihood_compatible(::Union{Quarantine, FlagOnly, RecordOnly}) = true
# A vaccination's susceptibility risk (`leaky_efficacy`) reaches the likelihood
# through `susceptibility_components`, and its infectiousness risk
# (`infectiousness_efficacy`) through `infectiousness_scaling`. A labelled dose
# belongs to a schedule of doses that block exposures as separate competing
# risks, and one effect per host cannot combine them. Any other hazard effect a
# vaccination has is not represented either: `RingVaccination`'s
# `post_exposure_efficacy` can abort an existing infection, which the
# likelihood's kernel does not see.
function infection_likelihood_compatible(v::Union{MassVaccination, GroupVaccination})
    return dose_label(v) === :default
end
function infection_likelihood_compatible(rv::RingVaccination)
    return dose_label(rv) === :default && !_maybe_positive(rv.post_exposure_efficacy)
end
function infection_likelihood_compatible(w::Union{CapacityConstrained, HeldCapacity})
    return infection_likelihood_compatible(w.intervention)
end
# A schedule that can close again lifts a removal (isolation, quarantine) for
# which the infection layer records no stretch. The likelihood would then evaluate
# the people it isolated as if they had never been removed.
function infection_likelihood_compatible(s::Scheduled)
    s.can_lapse && binding_release(s.intervention) && return false
    return infection_likelihood_compatible(s.intervention)
end
