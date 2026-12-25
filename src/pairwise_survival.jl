# ── Pairwise survival likelihood over a contact structure ────────────
#
# The contact-process density: the log-likelihood of an outbreak's *infection
# layer* (who is infected, and the latent infection time and infectious window
# of each) under a contact-interval kernel. It is the marginal pairwise
# likelihood of Kenah (2011). Who infected whom and the order of infections are
# both unobserved, and each infected susceptible's contribution sums the
# contact-interval hazard over every possible infector, with no ordering assumed.
#
# The density is a product over (susceptible, possible infector) pairs and does
# not depend on the kind of contact structure. Households, contact networks and
# any other relation of who could have infected whom use the same code and
# differ only in how the pairs are enumerated.

"""
    PairwiseSurvivalData(sus, start, stop, event)

Exposure data in survival-analysis form for [`pairwise_surv_loglik`](@ref): one
row per susceptible person and possible infector, giving the time over which
the person was exposed to that infector and whether they were infected at the
end of it. Row `r` covers the exposure interval `(start[r], stop[r]]` (days)
for susceptible person `sus[r]`, and `event[r]` is true if they were infected
at `stop[r]`. The rows record only exposure and infection, without who lives
where or the order of infections.
"""
struct PairwiseSurvivalData{
        T <: Real, VI <: AbstractVector, VS <: AbstractVector,
        VP <: AbstractVector, VB <: AbstractVector,
    }
    sus::VI
    start::VS
    stop::VP
    event::VB
    function PairwiseSurvivalData{T}(sus, start, stop, event) where {T <: Real}
        n = length(sus)
        (length(start) == n && length(stop) == n && length(event) == n) ||
            throw(ArgumentError("sus, start, stop and event must be the same length"))
        all(start[r] <= stop[r] for r in 1:n) ||
            throw(ArgumentError("each row needs start ≤ stop"))
        sus, start = _as_eltype(Int, sus), _as_eltype(T, start)
        stop, event = _as_eltype(T, stop), _as_eltype(Bool, event)
        return new{T, typeof(sus), typeof(start), typeof(stop), typeof(event)}(sus, start, stop, event)
    end
end

# An array with the right element type is kept as it is, including views and
# other array types. Anything else is converted.
_as_eltype(::Type{E}, x::AbstractVector{E}) where {E} = x
_as_eltype(::Type{E}, x) where {E} = E.(x)

# Promote the time type so callers don't have to spell it out; integer inputs
# widen to Float64.
function PairwiseSurvivalData(sus, start, stop, event)
    T = promote_type(eltype(start), eltype(stop), Float64)
    return PairwiseSurvivalData{T}(sus, start, stop, event)
end

Base.length(d::PairwiseSurvivalData) = length(d.sus)

# Row r's contact-interval distribution: a shared distribution, or a per-row
# callable `r -> Distribution` through which covariates enter.
_rowkernel(k::ContinuousUnivariateDistribution, r) = k
_rowkernel(k, r) = k(r)
function _rowkernel(::PairKernel, r)
    throw(
        ArgumentError(
            "PairKernel requires an InfectionLayer with source times; " *
                "for counting-process rows, supply a row-indexed kernel with those data"
        )
    )
end

"""
    pairwise_surv_loglik(kernel, data::PairwiseSurvivalData) -> Float64

Log-likelihood of exposure data in survival form, summed over who could have
infected whom: use it to estimate the contact interval from rows of
[`PairwiseSurvivalData`](@ref). Each infected person contributes the log of
the total hazard from their possible infectors at their infection time, and
every row subtracts the cumulative hazard over its exposure interval:

    ll = Σ_susceptible log Σ_{event rows} hazard(stop)
         − Σ_rows [cumhazard(stop) − cumhazard(start)]

People never infected are right-censored: they contribute only the probability
of escaping infection. `kernel` is the contact-interval distribution shared by
every row, or a function `r -> Distribution` of the row number for covariates.
The result is differentiable in the kernel's parameters, so it can be maximised
with Optim.jl or added to a Turing model with `@addlogprob!`.
"""
function pairwise_surv_loglik(kernel, data::PairwiseSurvivalData)
    groups = Dict{Int, Vector{Int}}()
    for r in eachindex(data.event)
        data.event[r] && push!(get!(groups, data.sus[r], Int[]), r)
    end

    ll = 0.0
    for (_, g) in groups
        ll += logsumexp([_loghazard(_rowkernel(kernel, r), data.stop[r]) for r in g])
    end
    for r in eachindex(data.stop)
        kr = _rowkernel(kernel, r)
        ll -= _cumhazard(kr, data.stop[r])
        data.start[r] > 0 && (ll += _cumhazard(kr, data.start[r]))
    end
    return ll
end

# ── The infection layer ──────────────────────────────────────────────

"""
    InfectionLayer

The record of who was infected when in an outbreak, together with who could
have infected whom (household members, or neighbours in a contact network).
This is the data [`pairwise_surv_loglik`](@ref) uses to estimate the contact
interval. A subtype holds, for each person `i` (numbered `1:n`):

- `infection_time[i]`: the infection time in days, `NaN` if never infected;
- `infectious_time[i]`: when they became infectious;
- `removal_time[i]`: when they stopped being infectious (recovery, death or
  isolation);
- `is_index[i]`: whether they were infected from outside the households or
  network;

and `community_end`, the day after which no more infections from outside arrive (only
used when there is a community hazard); spread within the households or network
continues after it. A subtype may also hold `host_times`, a named tuple of
further per-person time vectors such as `onset_time`, which a
[`PairKernel`](@ref) `state` function or a vaccine effect reads in the
likelihood as it reads `individual.state` in simulation. `missing` marks a
person without that time; `NaN` is a recorded value, as for the onset of an
asymptomatic case in a simulation.

Follow-up ends at [`followup_end`](@ref EpiBranch.followup_end): a
`followup_end` field when the subtype has one, and `Inf` otherwise. The
likelihood ignores everything after it. A person infected later counts as
uninfected until then, exposure stops there, and a case still infectious at the
end of follow-up can keep a removal time of `Inf`. Simulated outbreaks run to
the end and need no end of follow-up.

In real data the infection times are usually unobserved; they are known
exactly after a simulation and imputed (data augmentation) in inference. What
is observed, such as onsets and test results, comes from the natural history
and enters separately through [`progression_loglik`](@ref); the sum of the two is
the full log-likelihood of the augmented data. There is no closed-form
likelihood of the onsets alone, because the unobserved infection times cannot
be integrated out exactly.

[`infections`](@ref) read a simulated outbreak into an `InfectionLayer`. Each infected
person's infectious period starts at the process's `from` state and ends at
the earliest of its `until` states and the time the model's interventions take
them out of transmission, such as isolation or quarantine after tracing; these
are the same periods the simulation used. Any other change to transmission
must be built into the kernel passed to the likelihood, except changes to a
person's own susceptibility, which the model's interventions declare through
[`susceptibility_components`](@ref EpiBranch.susceptibility_components).
`loglikelihood(data, model)` for households and networks checks the model's
interventions with [`infection_likelihood_compatible`](@ref); where it
refuses, call `pairwise_surv_loglik` with a kernel that includes the extra
effects. Passing `followup_end` to `infections` evaluates the outbreak as if observation had stopped then.

To define a new kind of contact structure, a subtype also defines
[`contact_structure`](@ref EpiBranch.contact_structure);
[`compile_contact_pairs`](@ref) and [`pairwise_surv_loglik`](@ref) then work
on it with no further methods. `HouseholdInfections` and `NetworkInfections`
are the worked examples.

# When the likelihood is valid

The likelihood takes each person's infectious window, removal time and
vaccination dates as fixed data and says nothing about how they came about. It
is therefore a partial likelihood, conditional on the removals. That is valid
when removals and doses depend only on the observed history (onsets, detections,
the infections of household members or neighbours) and on parameters other than
the contact interval. Onset-triggered isolation and household or network
forward tracing meet this. A removal that depends on the unobserved
transmission tree, such as [`SourceTracing`](@ref), does not. It depends on who
infected whom, and conditioning on it biases the contact-interval estimate.
`infection_likelihood_compatible` accepts `SourceTracing` because it forwards to
its action, but the contact-interval estimate stays biased.
When building an `InfectionLayer` from real data, check that the removal
mechanism does not depend on who infected whom.
"""
abstract type InfectionLayer end

"""
    contact_structure(data::InfectionLayer)

Who could have infected whom in `data`, in a form
[`compile_contact_pairs`](@ref) accepts: a membership vector (people sharing a
label can all infect one another, as in households) or a list of contacts
(`contacts[i]` lists the people `i` can infect, as in a directed contact
network). An [`InfectionLayer`](@ref) subtype defines this.
"""
function contact_structure(data::InfectionLayer)
    throw(
        ArgumentError(
            "$(nameof(typeof(data))) needs a method for " *
                "`EpiBranch.contact_structure` naming who could have infected whom"
        )
    )
end

"""
    followup_end(data::InfectionLayer)

The day observation of `data` stopped. The pairwise likelihood covers
infections and exposure up to it and ignores everything after it. The default
reads a `followup_end` field when the [`InfectionLayer`](@ref) subtype has
one, and is `Inf` otherwise; a subtype that stores it elsewhere defines a
method.
"""
function followup_end(data::InfectionLayer)
    return hasproperty(data, :followup_end) ?
        data.followup_end : Inf
end

"""
    host_times(data::InfectionLayer)

Each person's recorded event times in `data` beyond the start and end of their
infectious period (such as `onset_time`), as a named tuple of vectors, with
`missing` for a person without that time. A [`PairKernel`](@ref) `state`
function or a vaccine effect reads these in the likelihood as it reads
`individual.state` in simulation. The default reads a `host_times` field when
the [`InfectionLayer`](@ref) subtype has one, and is empty otherwise; a
subtype that stores them elsewhere defines a method.
"""
function host_times(data::InfectionLayer)
    return hasproperty(data, :host_times) ? data.host_times : (;)
end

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
under, whose value is a vector of `(start, release)` pairs. A wrapper that can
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
components naming the same key must agree on this fraction, since the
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
layer is built; one named by neither raises an error, since nothing would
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
# Two components sharing a key must agree on that fraction, since a merged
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
# since `layer_host_times` merges every leaky key sharing one into a single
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
# instead of excluded, since a leak never rules its infector out.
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
# individual holds gives an all-`missing` column, since a run in which a policy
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

# ── Susceptibility effects ───────────────────────────────────────────

"""
    HazardScaling(start, factor, duration = Inf)

A change in one person's risk of infection from a given day, such as protection
from a vaccine: from day `start` on, every hazard of infection they face, from
each possible infector and from the community alike, is multiplied by
`factor`. `factor` is a non-negative number, or a function `dt -> Real` of the
days since `start` for protection that changes over time, such as waning.
Before `start` the hazard is unchanged, and so it is from `start + duration` on:
the protection lasts `duration` days (default `Inf`, it does not end).

One component of what [`susceptibility_components`](@ref
EpiBranch.susceptibility_components) returns.
"""
struct HazardScaling{S <: Real, F, D <: Real}
    start::S
    factor::F
    duration::D
    function HazardScaling(start::S, factor::F, duration::D = Inf) where {S <: Real, F, D <: Real}
        _check_scaling_factor(factor)
        duration < -floatmin(Float64) && throw(
            ArgumentError("a hazard scaling duration must be non-negative, got $duration")
        )
        return new{S, F, D}(start, factor, duration)
    end
end

function _check_scaling_factor(factor::Union{AbstractFloat, Integer, Rational})
    factor >= 0 || _negative_scaling_factor(factor)
    return nothing
end
# An AD number at zero compares by the sign of its derivative, so `factor < 0`
# would reject a factor of exactly zero that is being differentiated, such as
# `1 - leaky_efficacy` at leaky_efficacy 1. A threshold just below zero tests the value alone.
function _check_scaling_factor(factor::Real)
    factor < -floatmin(Float64) && _negative_scaling_factor(factor)
    return nothing
end
_check_scaling_factor(factor) = nothing
function _negative_scaling_factor(factor)
    throw(ArgumentError("a hazard scaling factor must be non-negative, got $factor"))
end

_scaling_at(factor::Real, dt) = factor
# A function factor is checked at each value it returns, since no single value
# stands for it when it is built.
function _scaling_at(factor, dt)
    value = factor(dt)
    _check_scaling_factor(value)
    return value
end

"""
    susceptibility_components(effect, host) -> components or nothing

How an intervention such as vaccination changes one person's risk of infection
in the pairwise likelihood (the `susceptibility` keyword of
[`pairwise_surv_loglik`](@ref)). `host` is a [`LayerHost`](@ref): the person's
`id`, `infection_time`, and the recorded event times under `host.state`.

It returns `nothing`, the default, when `effect` leaves the person's risk
unchanged. Otherwise it returns `weight => modifier` pairs, each modifier a
[`HazardScaling`](@ref EpiBranch.HazardScaling) or `nothing` (no change), with
weights that are probabilities summing to one. The person's likelihood
contribution is the weighted mixture of the likelihood of their escapes and
infection under each modifier. One component describes an effect every
exposure shares; several describe an unobserved state drawn once per person
that then governs all their exposures together.

For a vaccination's `VaccineEffect` this is the protected person's component,
`1 => HazardScaling(τ, 1 - leaky_efficacy)` from the person's immunity time `τ`
(with `leaky_waning`, the factor is `dt -> 1 - leaky_efficacy * leaky_waning(dt)`, and
with `all_or_nothing_duration` the scaling ends after the person's duration).
With `all_or_nothing_efficacy < 1`, every weight is multiplied by that share and
a component `1 - all_or_nothing_efficacy => nothing` is added: a person the dose
does not protect is not protected. With `leaky_efficacy = 1` and
`all_or_nothing_efficacy = e` this is an all-or-nothing vaccine: weight `e` on
full protection and `1 - e` on none. A `Distribution` for `leaky_efficacy` or
`all_or_nothing_duration` is integrated over: a discrete one as a finite sum, with a
component for each value, and a continuous one by quadrature (QuadGK),
which ForwardDiff can differentiate. A function has no law to integrate and is
refused.
The immunity time is read from `:immunity_time` (`:immunity_time_<label>`
for a labelled dose), and a person without one is unchanged. Every
`AbstractVaccination` returns its `VaccineEffect`'s answer, and an
`InterventionWrapper` that of the intervention it wraps.

For a collection, such as a model's interventions, the one non-`nothing`
answer among them is used, and an `ArgumentError` is raised if more than one
changes the same person. To support a new kind of effect, define a method for
it and [`susceptibility_host_times`](@ref EpiBranch.susceptibility_host_times)
for the event times it reads. An effect on a person's infectiousness is declared
with [`infectiousness_scaling`](@ref EpiBranch.infectiousness_scaling).
"""
susceptibility_components(effect, host) = nothing

function susceptibility_components(components::Union{Tuple, AbstractVector}, host)
    found = nothing
    for component in components
        mixture = susceptibility_components(component, host)
        mixture === nothing && continue
        found === nothing || throw(
            ArgumentError(
                "more than one composed component modifies the susceptibility of " *
                    "host $(host.id); define `susceptibility_components` for a single " *
                    "effect combining them"
            )
        )
        found = mixture
    end
    return found
end

"""
    infectiousness_scaling(effect, host) -> HazardScaling or nothing

How an intervention such as vaccination changes the hazard one person exerts on
others in the pairwise likelihood (the `susceptibility` keyword of
[`pairwise_surv_loglik`](@ref), which takes the same effect). `host` is a
[`LayerHost`](@ref), as for [`susceptibility_components`](@ref
EpiBranch.susceptibility_components). It returns `nothing`, the default, when
`effect` leaves the person's infectiousness unchanged, and otherwise a
[`HazardScaling`](@ref EpiBranch.HazardScaling): from day `start`, every hazard
the person exerts on any other, through every route, is multiplied by `factor`,
until `start + duration`.

For a vaccination's `VaccineEffect` this is
`HazardScaling(τ, 1 - infectiousness_efficacy)` from the person's immunity time
`τ`, with `leaky_waning` as in `susceptibility_components`. It applies to every
vaccinated infector once immune, whether or not the vaccine protected them
against infection, and `all_or_nothing_duration` does not end it. A value drawn
from a distribution or a function is shared by all the people the infector
could infect, and the likelihood does not factorise over those people. A
`VaccineEffect` with a positive `infectiousness_efficacy` that is not a number
is therefore refused. An effect of your own that answers
for infectiousness defines a method, and
[`susceptibility_host_times`](@ref EpiBranch.susceptibility_host_times) for the
event times it reads. For a collection, the one non-`nothing` answer among them
is used, and an `ArgumentError` is raised if more than one changes the same
person.
"""
infectiousness_scaling(effect, host) = nothing

function infectiousness_scaling(components::Union{Tuple, AbstractVector}, host)
    found = nothing
    for component in components
        scaling = infectiousness_scaling(component, host)
        scaling === nothing && continue
        found === nothing || throw(
            ArgumentError(
                "more than one composed component modifies the infectiousness of " *
                    "host $(host.id); define `infectiousness_scaling` for a single " *
                    "effect combining them"
            )
        )
        found = scaling
    end
    return found
end

function infectiousness_scaling(effect::VaccineEffect, host)
    e = effect.infectiousness_efficacy
    e isa Union{AbstractFloat, Integer, Rational} && e == 0 && return nothing
    τ = get(host.state, _immunity_time_key(effect.dose_label), Inf)
    isfinite(τ) || return nothing
    _unshared_infectiousness(effect)
    return HazardScaling(τ, _leaky_factor(_fitted_infectiousness(e), effect.leaky_waning))
end

# An effect of your own that blocks onward transmission must say how the
# likelihood scales the infector's hazard: leaving it at the default would fit
# the model as if the vaccine did nothing to infectiousness.
function infectiousness_scaling(effect::AbstractVaccineEffect, host)
    _blocks_onward_by_hook(effect) && throw(
        ArgumentError(
            "the effect $(nameof(typeof(effect))) defines `blocked_onward_probability` " *
                "but has no `infectiousness_scaling` method, so a likelihood cannot " *
                "evaluate it. Define `EpiBranch.infectiousness_scaling(effect::" *
                "$(nameof(typeof(effect))), host)` returning a `HazardScaling`, or " *
                "`nothing` if it does not act on infectiousness"
        )
    )
    return nothing
end

function _blocks_onward_by_hook(effect::AbstractVaccineEffect)
    method = which(blocked_onward_probability, Tuple{typeof(effect), Any, Any})
    return method.sig != Tuple{typeof(blocked_onward_probability), AbstractVaccineEffect, Any, Any}
end

function infectiousness_scaling(v::AbstractVaccination, host)
    return infectiousness_scaling(vaccine_effect(v), host)
end

# The value drawn for an infector from a distribution or a function is one
# unobserved state shared by everyone they could infect. A mixture over it
# cannot be taken one susceptible at a time. The likelihood therefore takes
# the infectiousness protection only as a number, which applies to every
# vaccinated infector whether or not the vaccine protected them.
function _unshared_infectiousness(effect::VaccineEffect)
    effect.infectiousness_efficacy isa Real && return nothing
    throw(
        ArgumentError(
            "the likelihood takes `infectiousness_efficacy` only as a number: a " *
                "value drawn from a distribution or a function for a vaccinated " *
                "person is shared by everyone they could infect, so it cannot be " *
                "summed over one susceptible at a time. Simulate instead, or fit " *
                "with `infectiousness_efficacy` fixed at 0"
        )
    )
end

_fitted_infectiousness(e::Real) = _fitted_value_named(e, "infectiousness_efficacy")
function _fitted_value_named(value, name)
    (value < -floatmin(Float64) || value > 1 + eps(Float64)) && throw(
        ArgumentError("a vaccine's $name must lie in [0, 1], got $value")
    )
    return value
end

function susceptibility_components(effect::VaccineEffect, host)
    τ = get(host.state, _immunity_time_key(effect.dose_label), Inf)
    isfinite(τ) || return nothing
    components = _protected_components(effect, τ)
    return _with_share(components, effect.all_or_nothing_efficacy)
end

# An effect of your own reaches a likelihood only through a method written for
# it, since nothing says how its blocks scale a hazard.
function susceptibility_components(effect::AbstractVaccineEffect, host)
    throw(
        ArgumentError(
            "the effect $(nameof(typeof(effect))) has no `susceptibility_components` " *
                "method, so a likelihood cannot evaluate it. Define " *
                "`EpiBranch.susceptibility_components(effect::$(nameof(typeof(effect))), host)` " *
                "returning `weight => HazardScaling` pairs"
        )
    )
end

# Whether the vaccine protects a person is drawn once per person, before
# anything else, and governs every exposure they face, so the escape from all
# infectors sits inside the mixture. A person the dose does not protect has no
# protection.
_with_share(components, share) = components
# A plain 1 leaves the components as they are. An AD number at 1 still carries a
# derivative with respect to the share, so it gets its weights.
_is_one(r::Union{AbstractFloat, Integer, Rational}) = r == 1
_is_one(r) = false
function _with_share(components, share::Real)
    _is_one(share) && return components
    weighted = map(c -> (share * first(c)) => last(c), components)
    return (weighted..., (1 - share) => nothing)
end

function susceptibility_components(v::AbstractVaccination, host)
    return susceptibility_components(vaccine_effect(v), host)
end

# The components of a protected person: a hazard scaling from their immunity
# time `τ`, with their leaky efficacy and the duration of their protection
# each over its law. A number is one value; a discrete law is a component for
# each of its values; a continuous law is integrated over, inside the
# component that holds it.
function _protected_components(effect::VaccineEffect, τ)
    waning = effect.leaky_waning
    return _over(
        effect.leaky_efficacy, :leaky_efficacy, nothing,
        x -> _over(
            effect.all_or_nothing_duration, :all_or_nothing_duration, τ,
            duration -> (1 => HazardScaling(τ, _leaky_factor(x, waning), duration),)
        )
    )
end

_leaky_factor(x, ::Nothing) = 1 - x
_leaky_factor(x, waning) = dt -> 1 - x * waning(dt)

# `build(value)` gives the components for a value of the law `law`. `truncate`
# is the day the law's variable is measured from when it is a duration, so that
# its integral stops at the end of the person's follow-up, and `nothing` for a
# parameter that is not.
_over(value::Real, name, truncate, build) = build(_fitted_value(value, name))
function _over(law::DiscreteUnivariateDistribution, name, truncate, build)
    _check_law_support(law, name)
    isfinite(maximum(law)) || throw(
        ArgumentError(
            "`$name` is a discrete distribution with unbounded support; the " *
                "likelihood sums over a finite set of values, so give it one that is bounded"
        )
    )
    return Tuple(
        (pdf(law, v) * first(c)) => last(c)
            for v in support(law) for c in build(_fitted_value(v, name))
    )
end
function _over(law::ContinuousUnivariateDistribution, name, truncate, build)
    _check_law_support(law, name)
    return (1 => IntegratedScaling(law, v -> _as_modifier(build(v)), truncate),)
end
function _over(law, name, truncate, build)
    throw(
        ArgumentError(
            "`$name` must be a number or a Distribution for the likelihood, got " *
                "$(typeof(law)); a function draws a value per vaccinated individual in " *
                "simulation and has no law to integrate. Pass a `Distribution` to fit it"
        )
    )
end

# A value of `leaky_efficacy` is a probability and a duration is not negative.
function _fitted_value(value, name)
    name === :leaky_efficacy && return _fitted_efficacy(value)
    value < -floatmin(Float64) && throw(
        ArgumentError("`$name` must not be negative, got $value")
    )
    return value
end

function _check_law_support(law, name)
    lo = _support_bound(minimum, law)
    hi = _support_bound(maximum, law)
    if name === :leaky_efficacy
        (lo !== nothing && hi !== nothing && 0 <= lo && hi <= 1) || throw(
            ArgumentError("`leaky_efficacy` must have support within [0, 1], got $law")
        )
    else
        (lo !== nothing && lo >= 0) || throw(
            ArgumentError("`$name` must have non-negative support, got $law")
        )
    end
    return nothing
end

# A weighted finite sum of modifiers, the unobserved state drawn once per person
# inside a continuous mixture.
struct FiniteMixture{C}
    components::C
end

# A continuous mixture of modifiers: `build(x)` is the modifier for the value
# `x` of `law`, integrated against the law's density. `start` is set when `x`
# is a duration measured from that day.
struct IntegratedScaling{L, F, S}
    law::L
    build::F
    start::S
end

# A component list with one weight-1 component is that component's modifier;
# several are a finite mixture of them.
function _as_modifier(components)
    length(components) == 1 && _is_one(first(first(components))) && return last(first(components))
    return FiniteMixture(components)
end

# The probability of a number in [0, 1] for the likelihood: one population-level
# value, drawn per person in simulation, whose law the caller can pass instead.
function _fitted_efficacy(leaky_efficacy::Union{AbstractFloat, Integer, Rational})
    0 <= leaky_efficacy <= 1 || _efficacy_out_of_range(leaky_efficacy)
    return leaky_efficacy
end
# An AD number at a bound compares by the sign of its derivative, as for a
# scaling factor, so thresholds just outside [0, 1] test the value alone.
function _fitted_efficacy(leaky_efficacy::Real)
    (leaky_efficacy < -floatmin(Float64) || leaky_efficacy > 1 + eps(Float64)) &&
        _efficacy_out_of_range(leaky_efficacy)
    return leaky_efficacy
end
function _efficacy_out_of_range(leaky_efficacy)
    throw(ArgumentError("a vaccine's leaky_efficacy must lie in [0, 1], got $leaky_efficacy"))
end

"""
    susceptibility_host_times(component) -> Tuple of Symbols

The event times (keys of `individual.state`) that `component`'s
[`susceptibility_components`](@ref EpiBranch.susceptibility_components) reads,
such as a vaccinee's immunity time. `infections` records them in the infection record's `host_times`
whenever the model includes `component`. The default is `()`. An
`AbstractVaccination` reads its dose's immunity time, and an
`InterventionWrapper` the times of the intervention it wraps.
"""
susceptibility_host_times(component) = ()
function susceptibility_host_times(v::AbstractVaccination)
    return (_immunity_time_key(dose_label(v)),)
end

# The host times an infection layer read out of a `state` simulated from
# `model` records: those the caller names, and those the model's composed
# components read.
function _layer_host_time_keys(model::ModelSpec, host_times)
    return unique(
        Symbol[
            collect(Symbol, host_times);
            [key for component in model.interventions for key in susceptibility_host_times(component)];
            _removal_gap_keys(model);
            first.(_leaky_gap_keys(model))
        ]
    )
end

# Every stretch under `keys` merged into one column, sorted and disjoint, as
# a host removed by either of two removals is removed.
function _merged_gap_column(columns, keys, individuals)
    return map(eachindex(individuals)) do i
        stretches = mapreduce(
            key -> coalesce(columns[key][i], _NO_STRETCHES), vcat, keys;
            init = _NO_STRETCHES
        )
        return merge_stretches(stretches)
    end
end

"""
    layer_host_times(state::SimulationState, model::ModelSpec, host_times)

The named per-host time columns an infection layer reads out of a simulated
`state`: those named in `host_times` plus the removal stretches of `model`'s
interventions, under `EpiBranch.REMOVAL_STRETCHES_KEY` for the completely
blocking removals (merged into one column) and `EpiBranch.LEAKY_REMOVAL_STRETCHES_KEY`
for the leaky ones (merged into another, apart, so the likelihood can tell them
apart; see [`removal_block_probability`](@ref EpiBranch.removal_block_probability)).
A host removed by either of two removals of the same kind is removed, so each
merge is a union. A layer built without these columns is evaluated as if nothing
were ever removed, so a structure whose layer holds host times passes them on
under those keys. Calls [`validate_removal_gap_keys`](@ref
EpiBranch.validate_removal_gap_keys) first.
"""
function layer_host_times(state::SimulationState, model::ModelSpec, host_times)
    validate_removal_gap_keys(state, model)
    columns = _host_time_columns(state, _layer_host_time_keys(model, host_times))
    gap_keys = _removal_gap_keys(model)
    leaky_keys = _leaky_gap_keys(model)
    result = columns
    if !isempty(gap_keys)
        merged = _merged_gap_column(columns, gap_keys, individuals(state))
        result = merge(result, NamedTuple{(REMOVAL_STRETCHES_KEY,)}((merged,)))
    end
    if !isempty(leaky_keys)
        leaks = unique(last.(leaky_keys))
        length(leaks) == 1 || throw(
            ArgumentError(
                "composing more than one leaky removal with a different " *
                    "surviving fraction ($leaks) in one model is not yet " *
                    "supported by the pairwise likelihood"
            )
        )
        merged = _merged_gap_column(columns, first.(leaky_keys), individuals(state))
        leak = leaks[1]
        tagged = [[(a, b, leak) for (a, b) in host] for host in merged]
        result = merge(result, NamedTuple{(LEAKY_REMOVAL_STRETCHES_KEY,)}((tagged,)))
    end
    return result
end

"""
    validate_infection_likelihood(model::ModelSpec)

Throw an `ArgumentError` unless the attributes, progression and every
intervention of `model` declare [`infection_likelihood_compatible`](@ref). A
`loglikelihood` method for an [`InfectionLayer`](@ref) calls it before evaluating,
since the likelihood would otherwise take no account of an effect it cannot
represent.
"""
function validate_infection_likelihood(model::ModelSpec)
    for component in (model.attributes, model.progression, model.interventions)
        infection_likelihood_compatible(component) && continue
        throw(
            ArgumentError(
                "infection-layer likelihood cannot represent all effects of " *
                    "$(typeof(component)). Use pairwise_surv_loglik with an explicit " *
                    "effective kernel (and external_hazard where needed), or define " *
                    "infection_likelihood_compatible for an external component whose " *
                    "effects are fully represented by the layer's infectious windows."
            )
        )
    end
    return nothing
end

# ── Compiled pair layout ─────────────────────────────────────────────
#
# In inference the contact structure, the index cases and the set of
# ever-infected hosts are fixed across gradient evaluations; only the augmented
# infection and infectious times move. `ContactPairsLayout` holds everything
# that does not depend on those times: row → (susceptible, infector, the edge it
# travels along) and a susceptible-grouped index for the log-sum-exp. An
# evaluation is then a single pass over rows with no `Dict` and a streaming
# log-sum-exp, which keeps a reverse-mode AD tape short.

"""
    ContactPairsLayout

The list of who could have infected whom that the pairwise likelihood is
evaluated over, built once with [`compile_contact_pairs`](@ref) and reused
while infection times change during inference. Each row is one ordered
(susceptible, possible infector) pair, plus, when there is a community hazard,
one row per person for infection from outside. Rows whose exposure periods do
not overlap are kept and skipped when evaluating, so one layout works for every
set of infection times with the same contact structure and the same people
infected.

`component` gives each person's group in the contact structure (their
household, or their connected part of a contact network), numbered
`1:ncomponents`. [`pairwise_surv_loglik_by_component`](@ref) uses it to split
the likelihood by group, for a sampler that updates infection times one group
at a time.
"""
struct ContactPairsLayout{
        V_is_ext <: AbstractVector,
        V_sus_row_ranges <: AbstractVector,
        V_sus <: AbstractVector,
        V_infector <: AbstractVector,
        V_contact_index <: AbstractVector,
        V_sus_unique <: AbstractVector,
        V_sus_row_order <: AbstractVector,
        V_no_rows <: AbstractVector,
        V_component <: AbstractVector,
        V_route <: AbstractVector,
        V_sus_position <: AbstractVector,
        V_infector_ptr <: AbstractVector,
        V_infector_rows <: AbstractVector,
    }
    sus::V_sus                       # row r → susceptible host id
    infector::V_infector                  # row r → infector host id (0 = external)
    contact_index::V_contact_index             # row r → position of sus in the infector's contact list (0 = none)
    is_ext::V_is_ext
    sus_unique::V_sus_unique                # susceptibles that have ≥1 row
    sus_row_ranges::V_sus_row_ranges            # row indices in `sus_row_order`
    sus_row_order::V_sus_row_order             # row indices, susceptible-grouped
    no_rows::V_no_rows                   # hosts not conditioned on that have no row
    external::Bool
    explain_index::Bool                    # whether index cases got an external row too
    nhosts::Int                            # population the layout was compiled for
    component::V_component                 # host → connected-component id (1:ncomponents)
    ncomponents::Int                       # number of connected components of the contact structure
    route::V_route                     # row r → transmission route (always 1 with a single route)
    sus_position::V_sus_position              # host → index into `sus_unique` (0 = no rows)
    infector_ptr::V_infector_ptr              # infector i's rows: infector_rows[infector_ptr[i]:infector_ptr[i + 1] - 1]
    infector_rows::V_infector_rows             # row indices, infector-grouped (external rows left out)
end

Base.length(L::ContactPairsLayout) = length(L.sus)

function _check_host_masks(n, is_index, infected)
    (length(is_index) == n && length(infected) == n) || throw(
        ArgumentError(
            "the contact structure, is_index and infected must cover the same hosts"
        )
    )
    return nothing
end

# The 1:ncomponents grouping of a contact structure, so that
# `pairwise_surv_loglik_by_component` can attribute rows to the household or
# network component they fall in. A membership vector's labels are already the
# components; an adjacency list needs its connectivity found, undirected,
# since a susceptible and its possible infectors must be updated together
# whichever way the edge between them points.
function _structure_components(membership::AbstractVector{<:Integer})
    ids = Dict{Int, Int}()
    component = Vector{Int}(undef, length(membership))
    for i in eachindex(membership)
        component[i] = get!(ids, membership[i], length(ids) + 1)
    end
    return component, length(ids)
end

function _structure_components(contacts::AbstractVector{<:AbstractVector{<:Integer}})
    n = length(contacts)
    parent = collect(1:n)
    function _root(x)
        while parent[x] != x
            parent[x] = parent[parent[x]]
            x = parent[x]
        end
        return x
    end
    for i in 1:n, j in contacts[i]
        1 <= j <= n || continue
        ri, rj = _root(i), _root(j)
        ri == rj || (parent[ri] = rj)
    end
    ids = Dict{Int, Int}()
    component = Vector{Int}(undef, n)
    for i in 1:n
        component[i] = get!(ids, _root(i), length(ids) + 1)
    end
    return component, length(ids)
end

# Group rows by susceptible for the per-susceptible log-sum-exp, and wrap up.
# Hosts that are explained (all of them with a community hazard, all but the
# index cases without one) and have no possible infector are listed apart, since
# an infection of one has zero density.
function _contact_pairs_layout(
        sus, infector, contact_index, is_ext, external, explain_index,
        conditioned, n, component, ncomponents, route
    )
    n_rows = length(sus)
    sus_row_order = sortperm(sus)
    sus_unique = Int[]
    sus_row_ranges = UnitRange{Int}[]
    if n_rows > 0
        s_prev = sus[sus_row_order[1]]
        push!(sus_unique, s_prev)
        range_lo = 1
        for k in 2:n_rows
            s_k = sus[sus_row_order[k]]
            if s_k != s_prev
                push!(sus_row_ranges, range_lo:(k - 1))
                push!(sus_unique, s_k)
                range_lo = k
                s_prev = s_k
            end
        end
        push!(sus_row_ranges, range_lo:n_rows)
    end
    has_rows = falses(n)
    has_rows[sus_unique] .= true
    no_rows = [j for j in 1:n if !has_rows[j] && !conditioned[j]]
    sus_position = zeros(Int, n)
    sus_position[sus_unique] = eachindex(sus_unique)
    infector_ptr = zeros(Int, n + 1)
    for r in 1:n_rows
        is_ext[r] || (infector_ptr[infector[r] + 1] += 1)
    end
    infector_ptr[1] = 1
    cumsum!(infector_ptr, infector_ptr)
    infector_rows = Vector{Int}(undef, infector_ptr[end] - 1)
    fill_at = infector_ptr[1:n]
    for r in 1:n_rows
        is_ext[r] && continue
        i = infector[r]
        infector_rows[fill_at[i]] = r
        fill_at[i] += 1
    end
    return ContactPairsLayout(
        sus, infector, contact_index, is_ext, sus_unique,
        sus_row_ranges, sus_row_order, no_rows, external, explain_index, n,
        component, ncomponents, route, sus_position, infector_ptr, infector_rows
    )
end

"""
    ConditionOn

How the likelihood conditions on the index case: which people are taken as
given rather than explained by transmission within the contact structure, where
the community hazard does not explain them. [`RecruitedIndex`](@ref) and
[`EarliestInfected`](@ref) are the two supplied; a rule of your own needs only
a [`condition_mask`](@ref EpiBranch.condition_mask) method.
"""
abstract type ConditionOn end

"""
    RecruitedIndex()

Condition on the recruited index cases, `data.is_index`, as recorded.

Only those people are taken as given. Co-primary cases infected from outside at
about the same time are assumed to come from transmission within the contact
structure unless the model has a community hazard.
"""
struct RecruitedIndex <: ConditionOn end

"""
    EarliestInfected()

Condition on whichever person in each connected part of the contact structure
(each household, for households) has the earliest `infection_time`, and on the
lowest person number on a tie. The choice is recomputed from `data` on every call.
Only one person per group is taken as given.
"""
struct EarliestInfected <: ConditionOn end

"""
    condition_mask(rule::ConditionOn, data::InfectionLayer) -> AbstractVector{Bool}

Which people `rule` conditions on: a vector shaped like `data.is_index`, `true`
for each conditioned person and `false` elsewhere. One method per rule.
"""
condition_mask(::RecruitedIndex, data::InfectionLayer) = data.is_index

# The structure whose connected parts are the groups of a layer.
_component_structure(data::InfectionLayer) = contact_structure(data)
function condition_mask(::EarliestInfected, data::InfectionLayer)
    component, _ = _structure_components(_component_structure(data))
    n = length(component)
    earliest_time = Dict{Int, eltype(data.infection_time)}()
    earliest_host = Dict{Int, Int}()
    for i in 1:n
        t = data.infection_time[i]
        isnan(t) && continue
        c = component[i]
        if !haskey(earliest_time, c) || t < earliest_time[c]
            earliest_time[c] = t
            earliest_host[c] = i
        end
    end
    is_earliest = falses(n)
    is_earliest[collect(values(earliest_host))] .= true
    return is_earliest
end

"""
    compile_contact_pairs(membership::AbstractVector{<:Integer}, is_index, infected; external_hazard = 0.0, seeded = nothing)
    compile_contact_pairs(contacts::AbstractVector{<:AbstractVector{<:Integer}}, is_index, infected; external_hazard = 0.0, seeded = nothing)
    compile_contact_pairs(data::InfectionLayer; external_hazard = 0.0, condition_on = RecruitedIndex())

List once who could have infected whom, as a [`ContactPairsLayout`](@ref) to
reuse across likelihood evaluations during inference.

The contact structure is either a membership vector, where people sharing a
label can all infect one another (such as households), or a list of contacts,
where `contacts[i]` lists the people `i` can infect (a directed network; list
each contact both ways for an undirected one). A person's possible infectors
are their household members or the people listing them. A contact listed twice
counts as two separate contacts.

`infected` is true for each person infected in every set of infection times
the layout will be used with (their infection time may still be imputed). Only
infected people can infect others. `is_index` marks people infected from
outside, whom the likelihood takes as given and who appear only as infectors.

`external_hazard` is the community hazard the layout will be evaluated with.
With none (the default, `0.0`) the likelihood conditions on the `is_index`
people. With one, every infection is explained and each person gets an extra
row for infection from outside, index cases included, unless the source has
nothing infectious before the first case to explain one (as with
`MassActionHazard`), in which case index cases stay conditioned on. Evaluate the
layout with the same `external_hazard`.

The single-argument form reads the contact structure from `data` with
[`contact_structure`](@ref EpiBranch.contact_structure) and takes as infected
everyone with a non-`NaN` `infection_time`. `condition_on`, a
[`ConditionOn`](@ref) rule, says which people it takes as given where index
cases are not explained.

`seeded`, a mask like `is_index`, marks chosen initial cases. They are
conditioned on whatever the hazard, so they get no external row even when it
explains every other index case. The single-argument form reads it from
[`seeded_hosts`](@ref EpiBranch.seeded_hosts).
"""
function compile_contact_pairs(
        membership::AbstractVector{<:Integer},
        is_index::AbstractVector{Bool}, infected::AbstractVector{Bool};
        external_hazard = 0.0,
        seeded::Union{Nothing, AbstractVector{Bool}} = nothing
    )
    n = length(membership)
    _check_host_masks(n, is_index, infected)

    # Each member's contacts are the other members of the group, which the
    # adjacency method handles. A stable sort by label groups the members and
    # avoids a bucket for every possible label.
    order = sortperm(membership)
    contacts = Vector{Vector{Int}}(undef, n)
    g_lo = 1
    for k in 1:n
        if k == n || membership[order[k + 1]] != membership[order[k]]
            group = order[g_lo:k]
            for i in group
                contacts[i] = filter(!=(i), group)
            end
            g_lo = k + 1
        end
    end
    layout = compile_contact_pairs(
        contacts, is_index, infected; external_hazard, seeded
    )
    # A group has no per-edge list for a kernel to index into.
    fill!(layout.contact_index, 0)
    return layout
end

function compile_contact_pairs(
        contacts::AbstractVector{<:AbstractVector{<:Integer}},
        is_index::AbstractVector{Bool}, infected::AbstractVector{Bool};
        external_hazard = 0.0,
        seeded::Union{Nothing, AbstractVector{Bool}} = nothing
    )
    return _compile_route_pairs([contacts], is_index, infected, external_hazard, seeded)
end

# The layout over the contact lists of one or several routes, which share the
# hosts, the infected and index masks and the community hazard. Each row names
# the route of its pair; with one route that is always 1, as the single-route
# methods compile it.
function _compile_route_pairs(routes, is_index, infected, external_hazard, seeded)
    n = length(routes[1])
    for contacts in routes
        length(contacts) == n || throw(
            ArgumentError("every route's contact structure must cover the same $n hosts")
        )
    end
    _check_host_masks(n, is_index, infected)
    external = community_hazard_active(external_hazard)
    explain_index = external && _ext_explains_index(external_hazard)
    seeded === nothing || length(seeded) == n ||
        throw(ArgumentError("seeded must cover the same hosts as the contact structure"))
    # The hosts the likelihood takes as given rather than explaining: index
    # cases unless the hazard explains them, and chosen initial cases always.
    conditioned = [
        (!explain_index && is_index[j]) || (seeded !== nothing && seeded[j])
            for j in 1:n
    ]

    # Invert the out-lists of infected hosts into in-lists (compressed rows), so
    # each susceptible's possible infectors come out together, in infector order.
    inlists = map(routes) do contacts
        indeg = zeros(Int, n + 1)
        for i in 1:n
            infected[i] || continue
            for j in contacts[i]
                1 <= j <= n || throw(
                    ArgumentError(
                        "host $i lists contact $j, outside the $n hosts in the structure"
                    )
                )
                j == i || (indeg[j + 1] += 1)
            end
        end
        ptr = cumsum(indeg) .+ 1                  # in-edges of j: ptr[j]:(ptr[j+1]-1)
        src = Vector{Int}(undef, ptr[end] - 1)
        pos = Vector{Int}(undef, ptr[end] - 1)
        fill_at = ptr[1:n]
        for i in 1:n
            infected[i] || continue
            for (k, j) in enumerate(contacts[i])
                j == i && continue
                src[fill_at[j]] = i
                pos[fill_at[j]] = k
                fill_at[j] += 1
            end
        end
        (ptr, src, pos)
    end

    n_rows = 0
    for j in 1:n
        conditioned[j] && continue
        n_rows += external
        for (ptr, _, _) in inlists
            n_rows += ptr[j + 1] - ptr[j]
        end
    end
    sus = Vector{Int}(undef, n_rows)
    infector = Vector{Int}(undef, n_rows)
    contact_index = Vector{Int}(undef, n_rows)
    is_ext = Vector{Bool}(undef, n_rows)
    route = Vector{Int}(undef, n_rows)
    r = 0
    for j in 1:n
        conditioned[j] && continue
        if external
            r += 1
            sus[r] = j
            infector[r] = 0
            contact_index[r] = 0
            is_ext[r] = true
            route[r] = 1
        end
        for (ρ, (ptr, src, pos)) in enumerate(inlists), e in ptr[j]:(ptr[j + 1] - 1)
            r += 1
            sus[r] = j
            infector[r] = src[e]
            contact_index[r] = pos[e]
            is_ext[r] = false
            route[r] = ρ
        end
    end
    component, ncomponents = _structure_components(_merged_structure(routes))
    return _contact_pairs_layout(
        sus, infector, contact_index, is_ext, external, explain_index,
        conditioned, n, component, ncomponents, route
    )
end

# The contacts of each host over every route, as one adjacency list, for the
# components of the per-component likelihood.
_merged_structure(routes) = length(routes) == 1 ? routes[1] :
    [reduce(vcat, (route[i] for route in routes)) for i in eachindex(routes[1])]

function compile_contact_pairs(
        data::InfectionLayer; external_hazard = 0.0,
        condition_on::ConditionOn = RecruitedIndex()
    )
    infected = .!isnan.(data.infection_time)
    return compile_contact_pairs(
        contact_structure(data), condition_mask(condition_on, data), infected;
        external_hazard, seeded = seeded_hosts(data)
    )
end

"""
    seeded_hosts(data::InfectionLayer) -> Union{Nothing, AbstractVector{Bool}}

The hosts chosen as initial cases, which the likelihood takes as given even
when a community hazard explains every other infection. The default returns
`nothing`, for a layer that records none. A layer type that records them
returns a vector with the same shape as `data.is_index`.
"""
seeded_hosts(::InfectionLayer) = nothing

"""
    seeded_column(state::SimulationState) -> Vector{Bool}

Which of the people of a simulation were chosen as initial cases.
"""
seeded_column(state::SimulationState) =
    Bool[get(ind.state, :seeded, false) for ind in individuals(state)]

# A layer's `seeded` column over `n` hosts, none seeded where it is not given.
_seeded_mask(::Nothing, n) = fill(false, n)
function _seeded_mask(seeded, n)
    length(seeded) == n ||
        throw(ArgumentError("the contact structure and seeded must cover the same hosts"))
    return Vector{Bool}(seeded)
end

# ── The community hazard ─────────────────────────────────────────────
#
# A model with a contact structure can also introduce cases from outside it: a
# non-negative rate (a constant hazard), a continuous distribution on the
# non-negative reals (a calendar-time hazard), or a piecewise-constant calendar
# schedule such as `Steps` giving the daily rate directly, for a community
# hazard that changes on known days. Any of these is shared by everyone, or
# differs between people, given as a vector with one entry per person or as a
# function of the person's number returning their own rate, distribution or
# schedule. Its simulators and this likelihood share these helpers and agree
# on when the term applies and what it is for each person.

# A calendar schedule is the hazard itself, not a multiplier on some other
# kernel. Only one the package integrates exactly, like `Steps`, is accepted:
# its `calendar_shape` must be `PiecewiseConstantCalendar`, which also rules
# out a plain function (read instead as one rate or distribution per person)
# and a `Real` or `AbstractVector` (neither defines `calendar_multiplier`).
_is_calendar_external(source) = hasmethod(calendar_multiplier, Tuple{typeof(source), Float64}) &&
    calendar_shape(source) isa PiecewiseConstantCalendar

# The daily rate a calendar schedule gives, as a survival distribution: a unit
# hazard (`Exponential(1.0)`) scaled by the schedule from calendar day 0. Its
# cumulative hazard at τ is the schedule integrated over `[0, τ]`.
_calendar_external_survival(source) = _CalendarScaledKernel(Exponential(1.0), source, 0.0)

# A distribution with negative support is rejected, because introductions cannot
# happen before time 0. A function's values are checked as they are read, but
# also eagerly at construction (`_check_external`), as a vector's are.
_valid_external(α::Real) = α >= 0
_valid_external(d::ContinuousUnivariateDistribution) = minimum(d) >= 0
_valid_external(v::AbstractVector) = all(_is_person_external, v)
_valid_external(::Function) = true
_valid_external(source) = _is_calendar_external(source)
_normalise_external(α::Real) = float(α)
_normalise_external(d::ContinuousUnivariateDistribution) = d
_normalise_external(v::AbstractVector) = map(_normalise_external, v)
_normalise_external(f::Function) = f
_normalise_external(source) = source

_external_time_type(α::Real) = typeof(float(α))
_external_time_type(d::Distribution) = _kernel_time_type(d)
_external_time_type(v::AbstractVector) = mapreduce(_external_time_type, promote_type, v; init = Float64)
_external_time_type(::Steps{T}) where {T} = T
_external_time_type(f::Function) = _takes_person(f) ? Float64 : _external_time_type(f(1))
_external_time_type(::Any) = Float64

# One person's own external hazard: a rate, a distribution, or a calendar
# schedule, read through `calendar_multiplier`/`next_calendar_break` rather
# than a check for `Steps`, so a user-defined piecewise-constant schedule
# works here too, inside a vector or returned from a function.
_is_person_external(s) = (s isa Real || s isa ContinuousUnivariateDistribution) &&
    _valid_external(s) || _is_calendar_external(s)

# Throws unless person `j`'s own hazard `s` is a valid one, giving the same
# message for a vector element and a function's return value alike.
function _check_person_external(s, j)
    _is_person_external(s) || throw(
        ArgumentError(
            "external_hazard($j) must return a non-negative number, a " *
                "continuous distribution, or a piecewise-constant calendar " *
                "schedule such as `Steps`, got $s"
        )
    )
    return s
end

# Throws unless `source` is a valid external hazard for a population of `n`.
# A function is checked for every person here, as a vector's elements already
# are by `_valid_external`.
function _check_external(source, n::Integer)
    _valid_external(source) || throw(
        ArgumentError(
            "external_hazard must be a non-negative number, a continuous " *
                "distribution, a piecewise-constant calendar schedule such as " *
                "`Steps`, a vector of any of those with one per person, or a " *
                "function of the person's number returning one of them"
        )
    )
    source isa AbstractVector && length(source) != n && throw(
        DimensionMismatch(
            "external_hazard has $(length(source)) entries for $n people"
        )
    )
    if source isa Function && !_takes_person(source)
        for j in 1:n
            _check_person_external(source(j), j)
        end
    end
    return nothing
end

"""
    community_hazard_active(source) -> Bool

Whether the community hazard `source` is in force. A zero rate is not; a
distribution is always on. A per-person vector is on when anyone's is, and a
function or a calendar schedule is taken to be on. Define a method for a new
kind of hazard source.
"""
community_hazard_active(α::Real) = α > 0
community_hazard_active(::ContinuousUnivariateDistribution) = true
community_hazard_active(v::AbstractVector) = any(community_hazard_active, v)
community_hazard_active(::Function) = true
community_hazard_active(source) = true

# Whether a source can stand as the explanation for an index case, with
# nobody infectious yet to draw on: true for every built-in source (a rate, a
# distribution and a calendar schedule alike are in force from time 0), so
# `compile_contact_pairs` explains index cases exactly when the hazard is
# active. A source read off the outbreak's own infectious windows, such as
# `MassActionHazard`, has nothing infectious before the first case and
# overrides this to `false`, leaving index cases conditioned on as without an
# external hazard.
_ext_explains_index(source) = true

# The community hazard as a calendar-time survival distribution: a constant rate
# α is `Exponential(1/α)` (hazard α, cumulative α·t); a distribution is itself;
# a calendar schedule is its daily rate integrated from day 0.
_ext_survival(α::Real) = Exponential(1 / α)
_ext_survival(d::ContinuousUnivariateDistribution) = d
_ext_survival(source) = _calendar_external_survival(source)

"""
    community_introduction_law(source, j)

Person `j`'s introduction-time distribution under the community hazard
`source`, or `nothing` when they face none. A calendar schedule is the same for
everyone, like a shared distribution. Define a method for a new kind of hazard
source.
"""
community_introduction_law(::Nothing, j) = nothing
community_introduction_law(d::ContinuousUnivariateDistribution, j) = d
community_introduction_law(α::Real, j) = community_hazard_active(α) ? _ext_survival(α) : nothing
community_introduction_law(v::AbstractVector, j) = community_introduction_law(v[j], j)
function community_introduction_law(f::Function, j)
    _takes_person(f) && throw(
        ArgumentError(
            "a rate that reads the person needs the data's recorded state"
        )
    )
    s = _check_person_external(f(j), j)
    return community_introduction_law(s, j)
end
community_introduction_law(source, j) = _calendar_external_survival(source)

_takes_person(f::Function) = hasmethod(f, Tuple{Int, Any})

"""
    community_introduction_law(source, j, person)

The law of person `j`, built as `person`. A rate function `(j, person) -> rate`
reads the attributes of the person here; every other source gives
`community_introduction_law(source, j)`.
"""
community_introduction_law(source, j, person) = community_introduction_law(source, j)
community_introduction_law(v::AbstractVector, j, person) =
    community_introduction_law(v[j], j, person)
function community_introduction_law(f::Function, j, person)
    _takes_person(f) || return community_introduction_law(f, j)
    s = _check_person_external(f(j, person), j)
    return community_introduction_law(s, j)
end

"""
    prepare_community_hazard(source)
    prepare_community_hazard(source, data)

The community hazard `source` with each rate turned into its introduction-time
distribution once, for the passes that read it person by person. The second
form also receives the `InfectionLayer` `data`, which a source read off the
infection record, such as [`MassActionHazard`](@ref), uses; every other source
ignores it. Define a method for a new kind of hazard source.
"""
prepare_community_hazard(α::Real) = community_introduction_law(α, 0)
prepare_community_hazard(d::ContinuousUnivariateDistribution) = d
prepare_community_hazard(v::AbstractVector) = map(s -> community_introduction_law(s, 0), v)
prepare_community_hazard(f::Function) = f
prepare_community_hazard(source) = _calendar_external_survival(source)

# Binds a `(j, person) -> rate` to the recorded `host_times` columns.
struct _RecordedPersonRate{F, H <: NamedTuple}
    rate::F
    columns::H
end
function community_introduction_law(r::_RecordedPersonRate, j)
    person = (; id = j, state = map(column -> column[j], r.columns))
    return community_introduction_law(r.rate, j, person)
end
function prepare_community_hazard(f::Function, data)
    _takes_person(f) || return f
    return _RecordedPersonRate(f, host_times(data))
end

prepare_community_hazard(source, data) = prepare_community_hazard(source)

# The parameter type of the community hazard over the `n` people, so that AD
# values in a fitted rate survive the reduction.
_ext_partype(d::ContinuousUnivariateDistribution, n) = Distributions.partype(d)
function _ext_partype(source, hosts)
    T = Union{}
    for j in (hosts isa Integer ? (1:hosts) : hosts)
        d = community_introduction_law(source, j)
        d === nothing || (T = promote_type(T, Distributions.partype(d)))
    end
    return T
end

# A community introduction time drawn under the hazard person `j` faces, or
# `Inf` when they face none.
function _ext_draw(rng::AbstractRNG, source, j::Integer, susceptibility)
    d = community_introduction_law(source, j)
    d === nothing && return oftype(float(susceptibility), Inf)
    return _traits_scaled_draw(rng, d, susceptibility)
end
function _ext_draw(rng::AbstractRNG, source, j::Integer, person::Individual)
    d = community_introduction_law(source, j, person)
    d === nothing && return oftype(float(person.susceptibility), Inf)
    return _traits_scaled_draw(rng, d, person.susceptibility)
end

# ── Mass action as an external hazard ────────────────────────────────
#
# Mass action gives every susceptible the same hazard, the force of infection
# β·I(t)/N, with I(t) the number of people the infection layer records as
# infectious at calendar time t. That count comes straight from the layer's own
# (known or augmented) infectious and removal times, so there is no ODE and no
# mean-field approximation: it is the same exact count the pairwise sources
# already read those times for. The count changes only where someone's window
# opens or closes, so it is a piecewise-constant calendar hazard, built once per
# evaluation and read through the same seam as a `Steps` schedule.

"""
    MassActionHazard(; transmission_rate, population = NoPopulation())

A frequency-dependent hazard for [`pairwise_surv_loglik`](@ref)'s
`external_hazard`: the mass-action force of infection, `transmission_rate *
I(t) / N`, for `N` the size of the [`Population`](@ref), where `I(t)` is the number of people the data's
[`InfectionLayer`](@ref) records as infectious at calendar time `t`. It is
read exactly off the layer's own `infectious_time` and `removal_time`, known or
augmented, with no ODE and no further approximation.

Pass it alone, for an outbreak with no structure beyond its size, or beside a
household or network contact structure, for mass action from the wider
community on top of exposure within it. The `population` is the mixing
population mass action spreads through, `Population(n)` or `population_size = n`
for short, which a traced household or network may be a part of, so `n` need
not match the number of people the data covers. Without one it is the people in
the data, which is the whole mixing population when every household is
included, and the sum of the household sizes is smaller than it when the
households are a sample.

`I(t)` counts only the people in the layer. When the layer is a sample of the
mixing population, infectious people outside it are missing from `I(t)`. The
community force of infection is then underestimated and `transmission_rate`
absorbs the difference. `transmission_rate` is therefore identified only when
the layer covers every infectious person in the mixing population. Beside a
household or network structure, the infectious household members of a
susceptible are counted in `I(t)` as well as in their own pairwise rows, as in
[`HomogeneousProcess`](@ref) with households. Keep this in mind when
interpreting `transmission_rate`.

For a sample, give the community force of infection directly as the
`external_hazard` instead of using `MassActionHazard`. It is a `Steps` schedule
over calendar time, for instance from surveillance incidence.

A person is counted in `I(t)` over `[infectious_time, removal_time)`, the
half-open window the simulator uses, as in a pairwise row. A secondary infected at the exact
moment their infector is removed is therefore not explained by that infector, but one infected at the
moment their infector becomes infectious is. Nobody is counted in their own `I(t)`.

With nobody infectious before the first case, mass action alone cannot explain
an index case: [`pairwise_surv_loglik`](@ref) conditions on index cases under
a `MassActionHazard` exactly as it does with no external hazard at all, even
though the hazard is otherwise in force for everybody else.

`transmission_rate` may be an automatic-differentiation value, as for
[`HomogeneousProcess`](@ref)'s field of the same name, so the likelihood stays
differentiable in it. Interventions enter as for any other source: one that
only starts or ends infectious windows is already reflected in `I(t)`, and one
that changes a person's own susceptibility, such as vaccination, reaches it
through [`susceptibility_components`](@ref EpiBranch.susceptibility_components)
like every other hazard they face.

This is a likelihood-only hazard: unlike a constant rate or a `Steps` schedule,
it cannot be passed as a process's own `external_hazard` to simulate from,
because it is read off an outbreak that already exists.

# Example

Mass action from a community of 800 on top of exposure within traced
households of 4:

```julia
using EpiBranch, Distributions, StableRNGs
truth = ModelSpec(
    HouseholdProcess(fill(4, 200), Exponential(4.0));
    progression = [Transition(:recovered; from = :infection, delay = 6.0, terminal = true)]
)
data = infections(simulate(truth; rng = StableRNG(3)), truth)
mass_action = MassActionHazard(; transmission_rate = 0.05, population = Population(800))
pairwise_surv_loglik(Exponential(4.0), data; external_hazard = mass_action)
```
"""
struct MassActionHazard{T <: Real}
    transmission_rate::T
    population::Union{NoPopulation, SinglePopulation}
end

function MassActionHazard(;
        transmission_rate, population = NoPopulation(), population_size = NoPopulation()
    )
    pop = _reject_immune(_population_input(population, population_size), "MassActionHazard")
    pop isa GroupedPopulation && throw(
        ArgumentError(
            "MassActionHazard mixes one population, so give `Population(n)`, not sizes by group"
        )
    )
    (isfinite(transmission_rate) && transmission_rate >= 0) || throw(
        ArgumentError("transmission_rate must be a finite, non-negative number (β ≥ 0)")
    )
    return MassActionHazard(float(transmission_rate), pop)
end

# The size of the population mass action spreads through: the one given, or the
# people in the data.
_mass_action_size(::NoPopulation, n_people::Integer) = max(Int(n_people), 1)
_mass_action_size(p::SinglePopulation, ::Integer) = p.size

_valid_external(::MassActionHazard) = true
community_hazard_active(m::MassActionHazard) = m.transmission_rate > 0
# Nobody is infectious before the first case, so mass action alone cannot
# explain one; the likelihood conditions on index cases under it instead.
_ext_explains_index(::MassActionHazard) = false

# A process's own `external_hazard` prepares without an outbreak to read, so a
# `MassActionHazard` given there (rather than to `pairwise_surv_loglik`) is
# caught here, before simulation reaches for a schedule it cannot build.
function prepare_community_hazard(::MassActionHazard)
    throw(
        ArgumentError(
            "MassActionHazard is read off an outbreak's own infection record and " *
                "cannot be simulated from; pass it as the `external_hazard` of " *
                "`pairwise_surv_loglik`, not of a process"
        )
    )
end

_refuse_mass_action(::Any, _) = nothing
function _refuse_mass_action(::MassActionHazard, what)
    throw(
        ArgumentError(
            "MassActionHazard counts the infectious from infectious and removal " *
                "times only, so it cannot represent $what. Use a pairwise kernel " *
                "with the same rate, `Exponential(population_size / transmission_rate)`, " *
                "as `loglikelihood` does for a `HomogeneousProcess`"
        )
    )
end

# The number infectious at calendar time t, population-wide, as a
# piecewise-constant step function: `counts[1]` (always 0, nobody infectious
# before the first window opens) up to `breaks[1]`, `counts[k + 1]` from
# `breaks[k]` on. It is its own survival distribution, with its own
# `cumhazard`, `hazard` and `loghazard` below, rather than a multiplier read
# through a `Steps`-style calendar schedule, because the two kinds of query
# need different conventions at a boundary (see `_mass_action_count`), and a
# shared schedule type cannot give both. `mass_action_schedule` builds one
# from a population's own windows; a companion package builds one from a
# single named route's.
struct _MassActionSchedule{Tt <: Real, Tv <: Real}
    β::Tv
    N::Int
    breaks::Vector{Tt}
    counts::Vector{Int}
    opens::Vector{Tt}
    closes::Vector{Tt}
    own_open::Vector{Tt}
    own_close::Vector{Tt}
    self::Int
end

# A person counts over `[open, close)`, the simulator's half-open window: a
# window opening at `t` is counted at `t`, and one closing at `t` is already
# gone. The person `self` faces the hazard from everybody else, so their own
# window, which opens no earlier than their own infection, is left out. A
# lookup in `breaks` would merge an opening and a closing at the same time,
# so it cannot be used here.
function _mass_action_count(s::_MassActionSchedule, t::Real)
    n = searchsortedlast(s.opens, t) - searchsortedlast(s.closes, t)
    if s.self > 0 && s.own_open[s.self] <= t < s.own_close[s.self]
        n -= 1
    end
    return n
end

_mass_action_rate(s::_MassActionSchedule, t::Real) = s.β * _mass_action_count(s, t) / s.N

SurvivalDistributions.hazard(s::_MassActionSchedule, t::Real) = _mass_action_rate(s, t)

function SurvivalDistributions.loghazard(s::_MassActionSchedule, t::Real)
    rate = _mass_action_rate(s, t)
    rate > 0 || return oftype(float(rate), -Inf)
    return log(rate)
end

# The step function's own area, summed segment by segment: an integral does
# not see which side of a boundary `_mass_action_count` counts as closed, so
# this is exact regardless of that convention.
function SurvivalDistributions.cumhazard(s::_MassActionSchedule, τ::Real)
    total = zero(float(τ))
    lo = zero(τ)
    for idx in eachindex(s.breaks)
        hi = min(s.breaks[idx], τ)
        if hi > lo
            total += s.counts[idx] * (hi - lo)
            lo = hi
        end
        lo < τ || break
    end
    # When nobody is left infectious the tail adds nothing, even for an
    # unbounded τ, where `0 * Inf` would give NaN.
    lo < τ && s.counts[end] > 0 && (total += s.counts[end] * (τ - lo))
    return total * s.β / s.N
end

Base.maximum(::_MassActionSchedule) = Inf
Distributions.partype(s::_MassActionSchedule{Tt, Tv}) where {Tt, Tv} = promote_type(Tt, Tv)

"""
    mass_action_schedule(m, infectious_time, removal_time)

The mass-action hazard schedule for a population: every window opening or
closing, over whichever hosts and windows the caller gives (the infectious
windows of the whole population for a plain `InfectionLayer`, or those of one
route for a routed one), folded into the running count between them. An open
window with no recorded close (still infectious at the end of the data) never
closes the count back down.
"""
function mass_action_schedule(
        m::MassActionHazard, infectious_time::AbstractVector{<:Real},
        removal_time::AbstractVector{<:Real}
    )
    Tt = promote_type(eltype(infectious_time), eltype(removal_time), Float64)
    events = Tuple{Tt, Int}[]
    for i in eachindex(infectious_time)
        isfinite(infectious_time[i]) || continue
        push!(events, (Tt(infectious_time[i]), 1))
        isfinite(removal_time[i]) && push!(events, (Tt(removal_time[i]), -1))
    end
    sort!(events; by = first)
    opens = Tt[e[1] for e in events if e[2] == 1]
    closes = Tt[e[1] for e in events if e[2] == -1]

    breaks = Tt[]
    counts = Int[0]
    count = 0
    k = 1
    while k <= length(events)
        t = events[k][1]
        while k <= length(events) && events[k][1] == t
            count += events[k][2]
            k += 1
        end
        push!(breaks, t)
        push!(counts, count)
    end
    Tv = promote_type(typeof(m.transmission_rate), Float64)
    N = _mass_action_size(m.population, length(infectious_time))
    own_open = Tt[isfinite(t) ? Tt(t) : Tt(Inf) for t in infectious_time]
    own_close = Tt[Tt(t) for t in removal_time]
    return _MassActionSchedule(
        Tv(m.transmission_rate), N, breaks, counts, opens, closes, own_open, own_close, 0
    )
end

function prepare_community_hazard(m::MassActionHazard, data::InfectionLayer)
    _schedule_is_exact(data, nothing) ||
        _refuse_mass_action(m, "an isolation that ends or leaks")
    return mass_action_schedule(m, data.infectious_time, data.removal_time)
end

# Every person shares the one population-wide schedule, except that their own
# window is left out of their own `I(t)`.
function community_introduction_law(s::_MassActionSchedule, j)
    j isa Integer && 1 <= j <= length(s.own_open) || return s
    return _MassActionSchedule(
        s.β, s.N, s.breaks, s.counts, s.opens, s.closes, s.own_open, s.own_close, j
    )
end
_ext_partype(s::_MassActionSchedule, n) = Distributions.partype(s)

# ── A sum of external sources ────────────────────────────────────────

"""
    SumHazard(sources...)
    source1 + source2

The external hazard that is the sum of several sources, for
the `external_hazard` argument of [`pairwise_surv_loglik`](@ref): each person faces the
hazards of all the sources at once, and an infection is attributed to
whichever source infects first. Each source is anything `external_hazard` accepts on its own: a
rate, a distribution, a calendar schedule such as `Steps`, a per-person vector
or function of those, or a [`MassActionHazard`](@ref). `+` builds one when
either side is a [`MassActionHazard`](@ref) or a `SumHazard`.

The sum explains an index case whenever at least one active source does. A
constant or calendar importation hazard explains one from time 0, but mass
action alone does not. Mass action plus an importation rate therefore treats
index cases as importations instead of conditioning on them.

Like [`MassActionHazard`](@ref), a sum is likelihood-only: it cannot be passed
as the `external_hazard` of a process to simulate from.

# Example

Mass action from a community of 800 plus a constant importation rate:

```julia
mass_action = MassActionHazard(; transmission_rate = 0.05, population = Population(800))
pairwise_surv_loglik(Exponential(4.0), data;
    external_hazard = mass_action + 0.002)
```
"""
struct SumHazard{S <: Tuple}
    sources::S
end
SumHazard(sources...) = SumHazard(sources)
_refuse_mass_action(s::SumHazard, what) = foreach(p -> _refuse_mass_action(p, what), s.sources)

Base.:+(a::MassActionHazard, b::MassActionHazard) = SumHazard(a, b)
Base.:+(a::MassActionHazard, b::SumHazard) = SumHazard(a, b.sources...)
Base.:+(a::SumHazard, b::MassActionHazard) = SumHazard(a.sources..., b)
Base.:+(a::SumHazard, b::SumHazard) = SumHazard(a.sources..., b.sources...)
Base.:+(a::MassActionHazard, b) = SumHazard(a, b)
Base.:+(a, b::MassActionHazard) = SumHazard(a, b)
Base.:+(a::SumHazard, b) = SumHazard(a.sources..., b)
Base.:+(a, b::SumHazard) = SumHazard(a, b.sources...)

_valid_external(s::SumHazard) = !isempty(s.sources) && all(_valid_external, s.sources)
community_hazard_active(s::SumHazard) = any(community_hazard_active, s.sources)
# An inactive part (a zero rate) explains nothing, so only active parts count.
function _ext_explains_index(s::SumHazard)
    return any(p -> community_hazard_active(p) && _ext_explains_index(p), s.sources)
end

function _check_external(s::SumHazard, n::Integer)
    _valid_external(s) || throw(
        ArgumentError(
            "a SumHazard needs at least one source, each a valid external hazard"
        )
    )
    for p in s.sources
        _check_external(p, n)
    end
    return nothing
end

function prepare_community_hazard(::SumHazard)
    throw(
        ArgumentError(
            "a SumHazard is read for the likelihood only and cannot be " *
                "simulated from; pass it as the `external_hazard` of " *
                "`pairwise_surv_loglik`, not of a process"
        )
    )
end

# The sources prepared once, each against the data it may read.
struct _PreparedSum{S <: Tuple}
    sources::S
end
prepare_community_hazard(s::SumHazard, data) = _PreparedSum(map(p -> prepare_community_hazard(p, data), s.sources))

# One person's summed survival distribution: the hazards of their active parts
# add, and so do their cumulative hazards.
struct _SumSurvival{S <: Tuple}
    parts::S
end

function community_introduction_law(s::_PreparedSum, j, person = nothing)
    parts = Tuple(
        filter(
            !isnothing,
            [person === nothing ? community_introduction_law(p, j) : community_introduction_law(p, j, person) for p in s.sources]
        )
    )
    isempty(parts) && return nothing
    length(parts) == 1 && return only(parts)
    return _SumSurvival(parts)
end

function SurvivalDistributions.cumhazard(s::_SumSurvival, τ::Real)
    return sum(p -> cumhazard(p, τ), s.parts)
end
function SurvivalDistributions.hazard(s::_SumSurvival, t::Real)
    return sum(p -> hazard(p, t), s.parts)
end
function SurvivalDistributions.loghazard(s::_SumSurvival, t::Real)
    h = hazard(s, t)
    h > 0 || return oftype(float(h), -Inf)
    return log(h)
end
Base.maximum(s::_SumSurvival) = minimum(maximum, s.parts)
function Distributions.partype(s::_SumSurvival)
    return promote_type(map(Distributions.partype, s.parts)...)
end

# ── Evaluation ───────────────────────────────────────────────────────

# Row r's contact-interval distribution: a shared distribution, a per-edge
# vector parallel to the adjacency the layout was compiled from, or a callable
# `(infector, susceptible) -> Distribution` for covariates.
_pair_kernel(k::ContinuousUnivariateDistribution, layout::ContactPairsLayout, r, data) = k
function _pair_kernel(k::AbstractVector{<:AbstractVector}, layout::ContactPairsLayout, r, data)
    c = layout.contact_index[r]
    c > 0 || throw(
        ArgumentError(
            "a per-edge kernel needs a layout compiled from an adjacency list"
        )
    )
    return k[layout.infector[r]][c]
end
function _pair_kernel(k, layout::ContactPairsLayout, r, data)
    i = layout.infector[r]
    return pair_kernel(k, i, layout.sus[r], data.infection_time[i], _open_time(data, layout.route[r], i))
end

# A live PairKernel reads each host through its projection, applied here to the
# host as the infection layer records it.
function _pair_kernel(k::PairKernel, layout::ContactPairsLayout, r, data)
    i = layout.infector[r]
    j = layout.sus[r]
    result = k.callback(
        PairContext(i, j, data.infection_time[i]),
        k.state(_layer_host(data, i)), k.state(_layer_host(data, j))
    )
    return _finish_kernel(k, result, _open_time(data, layout.route[r], i))
end
function _pair_kernel(k::PairKernel{F, Nothing}, layout::ContactPairsLayout, r, data) where {F}
    i = layout.infector[r]
    return pair_kernel(k, i, layout.sus[r], data.infection_time[i], _open_time(data, layout.route[r], i))
end
function _pair_kernel(
        k::PairKernel{F, <:AbstractVector}, layout::ContactPairsLayout,
        r, data
    ) where {F}
    i = layout.infector[r]
    return pair_kernel(k, i, layout.sus[r], data.infection_time[i], _open_time(data, layout.route[r], i))
end

# Streaming logsumexp, so the per-susceptible reduction allocates no
# intermediate vector for reverse-mode AD to track. A -Inf term (a zero hazard)
# adds nothing to the sum and is skipped. An accumulator that saw only zero
# hazards then gives -Inf without taking -Inf - (-Inf). The test reads the value
# alone, since an AD dual at -Inf can hold NaN partials and so compare unequal.
mutable struct _LogSumExpAcc{T}
    m::T
    s::T
    nseen::Int
end
_LogSumExpAcc{T}() where {T} = _LogSumExpAcc{T}(T(-Inf), zero(T), 0)
function _push!(acc::_LogSumExpAcc{T}, x) where {T}
    if !(T <: Real)
        # Traced numbers cannot steer a branch.
        m = max(acc.m, x)
        shift = ifelse(m == -Inf, zero(m), m)
        acc.s = acc.s * exp(acc.m - shift) + exp(x - shift)
        acc.m = T(m)
        acc.nseen += 1
        return acc
    end
    _is_minus_inf(x) && return acc
    if acc.nseen == 0
        acc.m = T(x)
        acc.s = one(T)
    elseif x > acc.m
        acc.s = acc.s * exp(acc.m - x) + one(T)
        acc.m = T(x)
    else
        acc.s += exp(x - acc.m)
    end
    acc.nseen += 1
    return acc
end
_is_minus_inf(x) = isinf(x) & (x < 0)
_value(acc::_LogSumExpAcc{T}) where {T} = acc.nseen == 0 ? T(-Inf) : acc.m + log(acc.s)

# The parameter float type the kernel adds to the accumulator. In inference the
# fitted parameters are AD duals inside the kernel. The data's float type alone
# cannot hold them, and the streaming accumulator is typed to include them.
# A distribution gives its parameter type through `partype`; a per-edge or
# covariate kernel is probed on the first internal pair. With no internal pair
# the type falls back to `T`.
function _kernel_partype(
        kernel::ContinuousUnivariateDistribution, layout, data, ::Type{T}
    ) where {T}
    return Distributions.partype(kernel)
end
function _kernel_partype(kernel, layout, data, ::Type{T}) where {T}
    for r in eachindex(layout.is_ext)
        layout.is_ext[r] && continue
        return Distributions.partype(_pair_kernel(kernel, layout, r, data))
    end
    return T
end

# When and for how long the infector `i` of a pair on route `ρ` exposes others.
# A layer has one window per person and ignores the route; a layer over several
# routes has one per route.
@inline _open_time(data::InfectionLayer, ρ, i) = data.infectious_time[i]
@inline _close_time(data::InfectionLayer, ρ, i) = data.removal_time[i]

# The hosts the time vectors cover, and the number type they hold.
_covered_hosts(data::InfectionLayer) = min(
    length(data.infection_time), length(data.infectious_time), length(data.removal_time)
)
_time_eltype(data::InfectionLayer) = promote_type(
    eltype(data.infection_time), eltype(data.infectious_time), eltype(data.removal_time)
)

# The stretches an intervention took an infector out of route `ρ` for: every
# route that interventions end reads them. With one route this is always `gaps`.
_route_gaps(kernel, ρ, gaps) = gaps

# The checks and preparation for a subset of people, at a cost set by `hosts`:
# a per-person vector or function is read for those people only, and a
# `SumHazard` is handled source by source. Any other source is as in the full
# evaluation.
_check_external_hosts(source, n, hosts) = _check_external(source, n)
function _check_external_hosts(source::Union{Function, AbstractVector}, n, hosts)
    if source isa AbstractVector
        length(source) == n || throw(
            DimensionMismatch("external_hazard has $(length(source)) entries for $n people")
        )
    end
    source isa Function && _takes_person(source) && return nothing
    for j in hosts
        _check_person_external(source isa Function ? source(j) : source[j], j)
    end
    return nothing
end
function _check_external_hosts(s::SumHazard, n, hosts)
    isempty(s.sources) && throw(
        ArgumentError("a SumHazard needs at least one source, each a valid external hazard")
    )
    for p in s.sources
        _check_external_hosts(p, n, hosts)
    end
    return nothing
end
_prepare_hosts(source, data) = prepare_community_hazard(source, data)
_prepare_hosts(v::AbstractVector, data) = v
_prepare_hosts(s::SumHazard, data) = _PreparedSum(map(p -> _prepare_hosts(p, data), s.sources))

# Validation and type promotion shared by the layout-based forms of
# `pairwise_surv_loglik`: the community-hazard survival distribution, the time
# to truncate at, and the number type the reduction runs in, promoted against
# the kernel's parameter type so AD values in a fitted kernel survive it.
function _pairwise_setup(
        kernel, data, layout::ContactPairsLayout, external_hazard, hosts = nothing
    )
    external = community_hazard_active(external_hazard)
    external == layout.external ||
        throw(ArgumentError("layout.external = $(layout.external) but external_hazard = $external_hazard"))
    explain_index = external && _ext_explains_index(external_hazard)
    explain_index == layout.explain_index ||
        throw(
        ArgumentError(
            "layout.explain_index = $(layout.explain_index) but external_hazard = " *
                "$external_hazard needs $explain_index"
        )
    )
    # The @inbounds passes index the time vectors by host id up to the population
    # the layout was compiled for; guard against a `data` with fewer individuals.
    _covered_hosts(data) >= layout.nhosts ||
        throw(
        DimensionMismatch(
            "data covers fewer individuals than the layout " *
                "was compiled for ($(layout.nhosts))"
        )
    )
    if external
        if hosts === nothing
            _check_external(external_hazard, layout.nhosts)
        else
            _check_external_hosts(external_hazard, layout.nhosts, hosts)
        end
    end
    extsrc = if !external
        nothing
    elseif hosts === nothing
        prepare_community_hazard(external_hazard, data)
    else
        _prepare_hosts(external_hazard, data)
    end

    tfollow = followup_end(data)
    (!isnan(tfollow) && tfollow >= 0) || throw(
        ArgumentError(
            "followup_end must be a non-negative number (Inf allowed), got $tfollow"
        )
    )
    Tdata = promote_type(_time_eltype(data), typeof(tfollow), Float64)
    Text = external ? _ext_partype(extsrc, hosts === nothing ? layout.nhosts : hosts) : Union{}
    T = promote_type(Tdata, _kernel_partype(kernel, layout, data, Tdata), Text)
    return extsrc, convert(Tdata, tfollow), T
end

"""
    pairwise_surv_loglik(kernel, data::InfectionLayer, layout::ContactPairsLayout;
                         external_hazard = 0.0, susceptibility = nothing) -> Real
    pairwise_surv_loglik(kernel, data::InfectionLayer; external_hazard = 0.0,
                         susceptibility = nothing) -> Real

Log-likelihood of an outbreak in households or on a contact network, given who
was infected when and who could have infected whom: use it to estimate the
contact interval (and so the transmission rate) from such data. The data are
an [`InfectionLayer`](@ref), for example from `infections`. The likelihood sums over who infected whom, so the
transmission tree need not be known.

Each person accumulates hazard from every possible infector while that
infector is infectious and they are still uninfected, and each infected person
adds the log of the total hazard at their infection time. If an infected person
(other than one the likelihood conditions on) faces zero total hazard at their
infection time, because no possible infector can infect them then and there is
no infection from outside, the infection times are impossible under the model
and the result is `-Inf`.

`kernel` is the contact interval, in days from the start of the infector's
infectious period. It can be one distribution shared by every pair, a function
`(infector, susceptible) -> Distribution` of the two people's numbers for
covariates, a [`PairKernel`](@ref) that also uses the infector's infection time
(and, with a `state`, each person's record), or a vector of vectors parallel to
a contact list (`kernel[i][k]` for person `i`'s `k`-th listed contact).

`external_hazard` is infection from outside the households or network: a
constant rate per person per day, a distribution of the time of infection from
outside, or a piecewise-constant calendar schedule such as [`Steps`](@ref)
giving the daily rate directly, for a community hazard that changes on known
days. A rate, distribution or schedule is shared by everyone, or differs
between people: a vector with one per person, or a function `j -> rate,
distribution or schedule` of person `j`'s number, for example to give each
cluster of a trial its own calendar of community incidence. A function or a
calendar schedule is taken to be in force, so the likelihood explains index
cases as described next even if a function returns zero for everyone. Such
infections happen only in the first `data.community_end` days. A
[`MassActionHazard`](@ref) gives the whole population a shared, density-dependent
hazard instead, the mean-field force of infection from mass action read off
`data`'s own infectious windows, for example to add mass action from the wider
community to spread within a traced household or network, or on its own for a
population with no further structure.
With an external hazard, index cases are explained like any other case;
without one, the likelihood conditions on them, as it also does with a
`MassActionHazard`, which has nothing infectious before the first case to
explain one. Each person is exposed to the external hazard until the earlier
of their infection and `data.community_end`, so a person infected after `community_end`
must have been infected by a possible infector.
Spread within households or the network continues after `community_end`: a person
never infected is exposed over each possible infector's whole infectious
period.

`susceptibility` is an effect on people's own risk of infection, such as a
candidate [`VaccineEffect`](@ref) or a model's interventions; `nothing` (the
default) leaves every hazard as the kernel gives it. Through
[`susceptibility_components`](@ref EpiBranch.susceptibility_components) the
effect says how it scales every hazard a person faces, from possible infectors
and from outside alike. A `VaccineEffect` reads each person's immunity time
from the record's `host_times`, which `infections` records for a model
with vaccination; its
`leaky_efficacy` and `all_or_nothing_duration` must be a number or a `Distribution`,
which the likelihood integrates over (see
[`susceptibility_components`](@ref EpiBranch.susceptibility_components)); a
function is refused. The hazards of a person the vaccine protects, from their
immunity time on, are multiplied by `1 - leaky_efficacy`, or by
`1 - leaky_efficacy * leaky_waning(dt)` with `leaky_waning`, until the end of their
`all_or_nothing_duration`. With `all_or_nothing_efficacy < 1` on the effect,
a person's contribution is the mixture `a * Lʳ + (1 - a) * Lᵘ`, with `a` the
share the vaccine protects,
`Lʳ` the likelihood of their escapes and infection under that scaling and
`Lᵘ` the likelihood if unprotected. With `leaky_efficacy = 1`, `Lʳ` is the likelihood
if fully protected from their immunity time on (zero if they were infected
after it), an all-or-nothing vaccine. Whether the vaccine protects someone is
decided once per person and holds for all their exposures, so the escape from
all their possible infectors sits inside the mixture.

Everything is cut at [`followup_end(data)`](@ref EpiBranch.followup_end): a
person infected after it counts as uninfected until then, and no exposure
counts after it. This gives the same value as first cutting the data there:
later infections unobserved, and removal times and `community_end` capped at it.

In inference, build the layout once with [`compile_contact_pairs`](@ref) and
reuse it while the imputed infection times change; its `external` setting must
agree with `external_hazard`. The two-argument form builds a layout on each
call.

# Example

Estimate the mean contact interval from a simulated household outbreak:

```julia
using EpiBranch, Distributions, StableRNGs
truth = ModelSpec(HouseholdProcess(fill(4, 500), Exponential(4.0));
    progression = [Transition(:recovered; from = :infection, delay = 6.0, terminal = true)])
data = infections(simulate(truth; rng = StableRNG(3)), truth)
ll(scale) = pairwise_surv_loglik(Exponential(scale), data)
grid = 2.0:0.5:6.0
grid[argmax(ll.(grid))]   # close to the true mean of 4 days
```

!!! note "Gradients"
    The likelihood is differentiable in the kernel's parameters. A `Gamma`
    kernel or community hazard needs a reverse-mode automatic differentiation
    backend such as Mooncake, because ForwardDiff cannot differentiate its
    cumulative hazard. `Weibull` and `Exponential` work with either.

!!! warning "A vanishing community hazard is not the no-community case"
    The two condition on different things, and the log-likelihood jumps
    between them at `α = 0`. With `external_hazard = α > 0` an index case
    infected at time `t` contributes `log(α) − αt`, which falls to `-Inf` as
    `α → 0`, because a model that allows infection from outside has to explain
    the index cases it saw. At exactly `external_hazard = 0` index cases are
    conditioned on and contribute nothing, leaving a finite value. A likelihood
    ratio between "some community transmission" and "none" therefore cannot be
    read off by letting `α` approach zero: evaluate the two models separately.

    The jump is at that one point. Near it, the log-likelihood is
    `k log α − αT` up to terms free of `α`, where `k` counts the cases only the
    community can explain and `T` is the total time people are exposed to it.
    In `log α` this is a straight line of slope `k`.
"""
function pairwise_surv_loglik(
        kernel, data::InfectionLayer, layout::ContactPairsLayout;
        external_hazard = 0.0, susceptibility = nothing
    )
    return pairwise_reduce(
        _TotalLogLik(), kernel, data, layout; external_hazard, susceptibility
    )
end

# ── Susceptible-level mixtures ───────────────────────────────────────
#
# A susceptible a `susceptibility` effect modifies contributes the log-sum-exp
# over its mixture components of the log weight plus the escape and event terms
# under that component's modifier. One it leaves alone contributes through the same
# `_component_loglik` with no modifier.

# The mixture of each susceptible the effect modifies, by host id, or `nothing`
# when it modifies none, which evaluates the layer exactly as without an effect.
_host_mixtures(::Nothing, data, layout) = nothing
function _host_mixtures(effect, data, hosts)
    mixtures = Dict{Int, Any}()
    for j in hosts
        mixture = susceptibility_components(effect, _layer_host(data, j))
        mixture === nothing || (mixtures[j] = mixture)
    end
    return isempty(mixtures) ? nothing : mixtures
end

# The number type of the mixtures' weights and modifiers, so that an effect's
# fitted parameters (AD values) survive the reduction.
_mixtures_partype(::Nothing) = Union{}
function _mixtures_partype(mixtures::AbstractDict)
    return foldl(values(mixtures); init = Union{}) do S, mixture
        foldl(mixture; init = S) do S2, (weight, modifier)
            promote_type(S2, typeof(weight), _modifier_partype(modifier))
        end
    end
end
_modifier_partype(::Nothing) = Union{}
function _modifier_partype(m::HazardScaling)
    return promote_type(
        typeof(m.start), typeof(_scaling_at(m.factor, zero(m.start))), typeof(m.duration)
    )
end
function _modifier_partype(m::FiniteMixture)
    return foldl(m.components; init = Union{}) do S, (weight, modifier)
        promote_type(S, typeof(weight), _modifier_partype(modifier))
    end
end
function _modifier_partype(m::IntegratedScaling)
    return promote_type(
        Distributions.partype(m.law), _modifier_partype(m.build(max(minimum(m.law), 0)))
    )
end

# The infectiousness scaling of each infector in `hosts`' rows, by host id, or
# `nothing` when the effect scales none, which evaluates the layer exactly as
# without one.
_infector_scalings(::Nothing, data, layout, positions) = nothing
function _infector_scalings(effect, data, layout, positions)
    scalings = Dict{Int, Any}()
    for g in positions
        for k in layout.sus_row_ranges[g]
            r = layout.sus_row_order[k]
            layout.is_ext[r] && continue
            i = layout.infector[r]
            haskey(scalings, i) && continue
            scaling = infectiousness_scaling(effect, _layer_host(data, i))
            scaling === nothing || (scalings[i] = scaling)
        end
    end
    return isempty(scalings) ? nothing : scalings
end

_scalings_partype(::Nothing) = Union{}
function _scalings_partype(scalings::AbstractDict)
    return foldl(values(scalings); init = Union{}) do S, scaling
        promote_type(S, _modifier_partype(scaling))
    end
end

# A pair kernel with the infector's infectiousness scaling applied: the hazard
# at time `s` after the row opens, at calendar time `origin + s`, is the
# kernel's times the scaling's factor there. It lets the susceptible's own
# modifier act on top, since both only read the kernel's hazard and cumulative
# hazard.
struct _InfectorScaled{K, S <: HazardScaling, T <: Real} <: ContinuousUnivariateDistribution
    kernel::K
    scaling::S
    origin::T
end

_infector_kernel(pk, ::Nothing, i, origin) = pk
function _infector_kernel(pk, scalings, i, origin)
    scaling = get(scalings, i, nothing)
    return scaling === nothing ? pk : _InfectorScaled(pk, scaling, origin)
end

function SurvivalDistributions.cumhazard(k::_InfectorScaled, s::Real)
    return _scaled_cumhazard(k.scaling, k.kernel, k.origin, s)
end
function SurvivalDistributions.loghazard(k::_InfectorScaled, s::Real)
    return _scaled_loghazard(k.scaling, _loghazard(k.kernel, s), k.origin + s)
end
function SurvivalDistributions.hazard(k::_InfectorScaled, s::Real)
    m = k.scaling
    t = k.origin + s
    (t < m.start || t - m.start >= m.duration) && return hazard(k.kernel, s)
    return hazard(k.kernel, s) * _scaling_at(m.factor, t - m.start)
end
Base.minimum(k::_InfectorScaled) = minimum(k.kernel)
Base.maximum(k::_InfectorScaled) = maximum(k.kernel)
function Distributions.partype(k::_InfectorScaled)
    return promote_type(Distributions.partype(k.kernel), _modifier_partype(k.scaling))
end

# Cumulative hazard of `kernel` over row-relative time `[0, stop]` (calendar time
# `origin` plus that), under a modifier. A constant factor splits the integral
# exactly at `start`, since `cumhazard` is itself an integral of the hazard; a
# factor that varies is integrated numerically against the kernel's hazard.
_scaled_cumhazard(::Nothing, kernel, origin, stop) = _cumhazard(kernel, stop)
function _scaled_cumhazard(m::HazardScaling{<:Real, <:Real}, kernel, origin, stop)
    boundary = clamp(m.start - origin, zero(stop), stop)
    ending = _scaling_end(m, origin, boundary, stop)
    before = _cumhazard(kernel, boundary)
    tail = _cumhazard(kernel, ending) - before
    after = ending == stop ? zero(tail) : _cumhazard(kernel, stop) - _cumhazard(kernel, ending)
    # An infinite tail under a zero factor contributes nothing, where the
    # product would give NaN. A finite tail stays in the product so that the
    # derivative with respect to the factor survives a factor of exactly zero.
    iszero(m.factor) && !isfinite(tail) && return before + after
    return before + m.factor * tail + after
end
function _scaled_cumhazard(m::HazardScaling, kernel, origin, stop)
    boundary = clamp(m.start - origin, zero(stop), stop)
    ending = _scaling_end(m, origin, boundary, stop)
    before = _cumhazard(kernel, boundary)
    # A bounded profile's survival reaches zero at the top of its support, past
    # which its hazard is undefined, so the cumulative hazard is infinite there,
    # as the kernel's own `cumhazard` has it.
    # A window that closes before the effect starts has nothing to integrate,
    # and evaluating the factor there would read it before its start.
    boundary < stop || return before
    stop < maximum(kernel) || isfinite(_cumhazard(kernel, stop)) ||
        return oftype(float(before), Inf)
    during = if boundary < ending
        first(
            quadgk(
                s -> hazard(kernel, s) * _scaling_at(m.factor, origin + s - m.start),
                boundary, ending
            )
        )
    else
        zero(before)
    end
    after = ending == stop ? zero(before) : _cumhazard(kernel, stop) - _cumhazard(kernel, ending)
    return before + during + after
end

# Where, in time relative to the row's origin, the scaling ends: the end of its
# duration, or `stop` if that comes after the window or never.
function _scaling_end(m::HazardScaling, origin, boundary, stop)
    isinf(m.duration) && return stop
    return clamp(m.start + m.duration - origin, boundary, stop)
end

# The log-hazard `lh` at calendar time `t` under a modifier.
_scaled_loghazard(::Nothing, lh, t) = lh
function _scaled_loghazard(m::HazardScaling, lh, t)
    (t < m.start || t - m.start >= m.duration) && return lh
    return lh + log(_scaling_at(m.factor, t - m.start))
end

# Log-likelihood of susceptible `tj`'s rows (the range `rg` of
# `layout.sus_row_order`) with every hazard it faces under `modifier`: the
# escape over each row's at-risk window, and the log of the summed hazard at its
# infection if that falls within follow-up. With `modifier = nothing` this is
# the unmodified likelihood of the susceptible.
function _component_loglik(
        modifier, kernel, extsrc, data, layout, rg, tj, tfollow, ::Type{T},
        gaps = nothing, scalings = nothing
    ) where {T}
    infector = layout.infector
    is_ext = layout.is_ext
    tend = (isnan(tj) || tj > tfollow) ? tfollow : convert(typeof(tfollow), tj)
    ll = zero(T)
    @inbounds for k in rg
        r = layout.sus_row_order[k]
        if is_ext[r]
            extdist = community_introduction_law(extsrc, layout.sus[r])
            extdist === nothing && continue
            stop = min(tend, data.community_end)
            stop > 0 || continue
            ll -= _scaled_cumhazard(modifier, extdist, zero(stop), stop)
        else
            i = infector[r]
            ρ = layout.route[r]
            oi = _open_time(data, ρ, i)
            isfinite(oi) || continue
            oi < tend || continue
            stop = min(_close_time(data, ρ, i), tend) - oi
            stop > 0 || continue
            pk = _infector_kernel(_pair_kernel(kernel, layout, r, data), scalings, i, oi)
            rgaps = _route_gaps(kernel, ρ, gaps)
            ll -= _gapped_cumhazard(
                t -> _scaled_cumhazard(modifier, pk, oi, t),
                _host_stretches(rgaps, i), oi, stop, _host_leaky_stretches(rgaps, i)
            )
        end
    end
    (isnan(tj) || tj > tfollow) && return ll
    # The escape term can carry wider (AD) numbers than the probed `T`, as a
    # per-edge kernel's parameters are only seen on its rows.
    acc = _LogSumExpAcc{promote_type(T, typeof(ll))}()
    @inbounds for k in rg
        r = layout.sus_row_order[k]
        if is_ext[r]
            (tj >= 0 && tj <= data.community_end) || continue
            extdist = community_introduction_law(extsrc, layout.sus[r])
            extdist === nothing && continue
            _push!(acc, _scaled_loghazard(modifier, _fast_loghazard(extdist, tj), tj))
        else
            i = infector[r]
            ρ = layout.route[r]
            oi = _open_time(data, ρ, i)
            isfinite(oi) || continue
            rgaps = _route_gaps(kernel, ρ, gaps)
            if oi <= tj && tj < _close_time(data, ρ, i) && !_removed_at(rgaps, i, tj)
                pk = _infector_kernel(_pair_kernel(kernel, layout, r, data), scalings, i, oi)
                lh = _loghazard(pk, tj - oi) + _leak_log_at(rgaps, i, tj)
                _push!(acc, _scaled_loghazard(modifier, lh, tj))
            end
        end
    end
    v = _value(acc)
    _is_minus_inf(v) === true && return T(-Inf)
    return ll + v
end

# The log of a weighted sum of exponentials, `log(sum(w * exp(l)))` over
# `(w, l)` pairs, shifted by the largest finite `l`. Components at `-Inf` drop
# out, and the result is `-Inf` when none remain.
function _weighted_logsumexp(terms, ::Type{T}) where {T}
    m = T(-Inf)
    for (_, l) in terms
        _is_minus_inf(l) && continue
        m = _is_minus_inf(m) ? T(l) : max(m, T(l))
    end
    _is_minus_inf(m) && return T(-Inf)
    total = zero(T)
    for (weight, l) in terms
        _is_minus_inf(l) || (total += weight * exp(l - m))
    end
    return m + log(total)
end

# One modified susceptible's contribution: the log of its mixture.
function _mixture_loglik(
        mixture, kernel, extsrc, data, layout, g, tfollow, ::Type{T}, gaps = nothing,
        scalings = nothing
    ) where {T}
    j = layout.sus_unique[g]
    rg = layout.sus_row_ranges[g]
    tj = data.infection_time[j]
    # The weights enter linearly, never through `log(weight)`: a weight of
    # exactly zero would otherwise drop its component, and with it the
    # derivative of the mixture with respect to that weight.
    tend = (isnan(tj) || tj > tfollow) ? tfollow : tj
    terms = map(mixture) do (weight, modifier)
        weight => _loglik_under(modifier, tend, T) do m
            _component_loglik(m, kernel, extsrc, data, layout, rg, tj, tfollow, T, gaps, scalings)
        end
    end
    return _weighted_logsumexp(terms, T)
end

# The log-likelihood of a person under a modifier, `loglik(m)` evaluating one
# plain modifier. A mixture is evaluated over its components or integrated over
# its law. A duration's integral stops at the end of the person's follow-up,
# `tend`, since a protection that outlasts it changes nothing: the rest of the
# law's mass sits on the value at `tend`, through its survival function.
_loglik_under(loglik, m::Union{Nothing, HazardScaling}, tend, ::Type{T}) where {T} = loglik(m)
function _loglik_under(loglik, m::FiniteMixture, tend, ::Type{T}) where {T}
    terms = map(m.components) do (weight, modifier)
        weight => _loglik_under(loglik, modifier, tend, T)
    end
    return _weighted_logsumexp(terms, T)
end
function _loglik_under(loglik, m::IntegratedScaling, tend, ::Type{T}) where {T}
    density(x) = pdf(m.law, x) * exp(_loglik_under(loglik, m.build(x), tend, T))
    lo = max(minimum(m.law), 0)
    if m.start === nothing
        value, _ = quadgk(density, lo, maximum(m.law))
        return log(value)
    end
    horizon = tend - m.start
    horizon <= lo && return _loglik_under(loglik, m.build(max(horizon, zero(horizon)) + 1), tend, T)
    value, _ = quadgk(density, lo, horizon)
    # A protection outlasting the follow-up still holds at an infection on its
    # last day, so the tail is built with a duration one day beyond it.
    tail = ccdf(m.law, horizon) * exp(_loglik_under(loglik, m.build(horizon + 1), tend, T))
    return log(value + tail)
end


function pairwise_surv_loglik(
        kernel, data::InfectionLayer; external_hazard = 0.0,
        susceptibility = nothing
    )
    layout = compile_contact_pairs(data; external_hazard)
    return pairwise_surv_loglik(kernel, data, layout; external_hazard, susceptibility)
end

# ── Row-grouped reductions ───────────────────────────────────────────
#
# `pairwise_surv_loglik` and `pairwise_surv_loglik_by_component` evaluate the
# same two passes over `layout`'s rows and differ only in which rows add into
# a shared number and which add into their own. A `PairwiseReduction` says
# that, so the maths underneath is written once.

"""
    PairwiseReduction

How the pairwise likelihood is split into groups, for example by household,
age stratum or spatial patch, so that each group's log-likelihood is reported
separately. A subtype defines [`ngroups`](@ref EpiBranch.ngroups) (how many
groups) and [`group`](@ref EpiBranch.group) (which group a person's terms add
into), and nothing else. [`pairwise_surv_loglik`](@ref) puts everything into
one group; [`pairwise_surv_loglik_by_component`](@ref) groups by household or
connected part of the network. A new grouping is written the same way from
outside the package and evaluated with [`pairwise_reduce`](@ref
EpiBranch.pairwise_reduce).
"""
abstract type PairwiseReduction end

"""
    ngroups(reduction::PairwiseReduction) -> Int

How many groups `reduction` splits the pairwise likelihood into. A
[`PairwiseReduction`](@ref) subtype defines this.
"""
function ngroups(reduction::PairwiseReduction)
    throw(
        ArgumentError(
            "$(nameof(typeof(reduction))) needs a method for " *
                "`EpiBranch.ngroups` giving how many groups it sums rows into"
        )
    )
end

"""
    group(reduction::PairwiseReduction, host::Int) -> Int

Which of `reduction`'s `1:ngroups(reduction)` groups the likelihood terms of
person `host` add into. A [`PairwiseReduction`](@ref) subtype defines this.
"""
function group(reduction::PairwiseReduction, host)
    throw(
        ArgumentError(
            "$(nameof(typeof(reduction))) needs a method for " *
                "`EpiBranch.group` naming which group a host's rows add into"
        )
    )
end

# `pairwise_surv_loglik`'s grouping: every row shares the one group its
# scalar result is returned as.
struct _TotalLogLik <: PairwiseReduction end
ngroups(::_TotalLogLik) = 1
group(::_TotalLogLik, host) = 1

# `pairwise_surv_loglik_by_component`'s grouping: a row's group is its
# susceptible's connected component (shared with its infector, since the
# contact structure is what makes them a possible pair), read off the layout
# it was compiled from.
struct _ByComponent <: PairwiseReduction
    component::Vector{Int}
    ncomponents::Int
end
ngroups(r::_ByComponent) = r.ncomponents
group(r::_ByComponent, host) = r.component[host]

# The running state of a reduction: one number per group, and which groups
# are already known impossible; their rows are then skipped and their number
# stays -Inf regardless of what else would be added. A group's number widens
# if a row adds a wider type than it currently holds: a covariate kernel may
# hold its fitted parameters on only some rows, and the type probe behind the
# initial `T` can miss them. A vector element cannot widen as a bare local
# does, so `_add!` below checks and widens explicitly.
struct _GroupTotals{T}
    ll::Vector{T}
    infeasible::Vector{Bool}
end
function _GroupTotals(reduction::PairwiseReduction, ::Type{T}) where {T}
    n = ngroups(reduction)
    return _GroupTotals{T}([zero(T) for _ in 1:n], falses(n))
end

function _add!(reduction::PairwiseReduction, totals::_GroupTotals{T}, host, Δ) where {T}
    g = group(reduction, host)
    totals.infeasible[g] && return totals
    S = promote_type(T, typeof(Δ))
    widened = S === T ? totals : _GroupTotals{S}(convert(Vector{S}, totals.ll), totals.infeasible)
    widened.ll[g] += Δ
    return widened
end

function _infeasible!(reduction::PairwiseReduction, totals::_GroupTotals{T}, host) where {T}
    g = group(reduction, host)
    totals.ll[g] = T(-Inf)
    totals.infeasible[g] = true
    return totals
end

_is_infeasible(reduction::PairwiseReduction, totals::_GroupTotals, host) =
    totals.infeasible[group(reduction, host)]

# A reduction's result is its vector of group totals, bar `_TotalLogLik`'s
# single group, which is returned as the bare scalar `pairwise_surv_loglik`
# promises.
_result(::PairwiseReduction, totals::_GroupTotals) = totals.ll
_result(::_TotalLogLik, totals::_GroupTotals) = totals.ll[1]

"""
    pairwise_reduce(reduction::PairwiseReduction, kernel, data::InfectionLayer,
                     layout::ContactPairsLayout; external_hazard = 0.0,
                     susceptibility = nothing) -> Vector{<:Real}

The pairwise log-likelihood split into the groups of `reduction`, a
[`PairwiseReduction`](@ref): returns one log-likelihood per group,
`ngroups(reduction)` in all. [`pairwise_surv_loglik`](@ref) and
[`pairwise_surv_loglik_by_component`](@ref) are this call with their own
groupings; a new grouping (by stratum, by spatial patch) calls it directly with
its own `PairwiseReduction` subtype. The other arguments are as in
`pairwise_surv_loglik`.
"""
function pairwise_reduce(
        reduction::PairwiseReduction, kernel, data::InfectionLayer,
        layout::ContactPairsLayout; external_hazard = 0.0, susceptibility = nothing
    )
    extsrc, tfollow, T = _pairwise_setup(kernel, data, layout, external_hazard)
    mixtures = _host_mixtures(susceptibility, data, layout.sus_unique)
    scalings = _infector_scalings(susceptibility, data, layout, eachindex(layout.sus_unique))
    scalings === nothing || _refuse_mass_action(external_hazard, "an infectiousness scaling")
    # A per-edge or covariate kernel's parameter type is only known at run time;
    # the function barrier keeps the passes type-stable.
    return _pairwise_surv_loglik(
        kernel, extsrc, data, layout, tfollow, reduction,
        promote_type(T, _mixtures_partype(mixtures), _scalings_partype(scalings)),
        mixtures, scalings
    )
end

function _pairwise_surv_loglik(
        kernel, extsrc, data, layout, tfollow,
        reduction::PairwiseReduction, ::Type{T}, mixtures = nothing, scalings = nothing
    ) where {T}
    totals = _GroupTotals(reduction, T)
    # An infected host that is not conditioned on and has no possible infector
    # cannot have been infected, unless that infection falls after the end of
    # follow-up; mark its group before any pass runs.
    @inbounds for j in layout.no_rows
        tj = data.infection_time[j]
        (isnan(tj) || tj > tfollow) || (totals = _infeasible!(reduction, totals, j))
    end
    if !all(totals.infeasible)
        gaps = _removal_gaps(data)
        totals = _pairwise_susceptibles(
            reduction, kernel, extsrc, data, layout, tfollow, totals, mixtures, gaps,
            eachindex(layout.sus_unique), scalings
        )
    end
    return _result(reduction, totals)
end

# One pass over the susceptibles, each evaluated by `_component_loglik` (or
# `_mixture_loglik` where an effect modifies it) and added into its group. A
# susceptible is exposed to its possible infectors until it is infected, and to
# the community hazard until the earlier of that and `community_end`, after which
# there are no more introductions. Nothing is at risk after the end of
# follow-up, and a host infected after it has escaped until then as far as the
# data show. Every host in the layout is explained: an infected one with no
# positive hazard at its infection time has density zero, and its group is
# impossible: mark it rather than adding it, so that the derivative is zero
# too. Adding it would leave the derivatives of the other hosts' finite terms
# sitting alongside an infinite value, whereas the log-density is -Inf
# throughout a neighbourhood of the parameters, because impossibility is a
# discrete fact of the fixed times.
function _pairwise_susceptibles(
        reduction, kernel, extsrc, data, layout, tfollow, totals, mixtures = nothing,
        gaps = nothing, positions = eachindex(layout.sus_unique), scalings = nothing
    )
    @inbounds for g in positions
        j = layout.sus_unique[g]
        _is_infeasible(reduction, totals, j) && continue
        T = eltype(totals.ll)
        tj = data.infection_time[j]
        mixture = mixtures === nothing ? nothing : get(mixtures, j, nothing)
        v = if mixture === nothing
            _component_loglik(
                nothing, kernel, extsrc, data, layout, layout.sus_row_ranges[g], tj,
                tfollow, T, gaps, scalings
            )
        else
            _mixture_loglik(mixture, kernel, extsrc, data, layout, g, tfollow, T, gaps, scalings)
        end
        totals = _is_minus_inf(v) === true ? _infeasible!(reduction, totals, j) : _add!(reduction, totals, j, v)
    end
    return totals
end

# ── Per-component contributions ──────────────────────────────────────
#
# A sampler that updates the latent infection layer one connected component at
# a time (a household, say) accepts or rejects the move on that component's
# own share of the log-likelihood. Every row's susceptible and infector share a
# component, since the contact structure is what makes them a possible pair, so
# the total is exactly the sum of the per-component contributions below.

"""
    pairwise_surv_loglik_by_component(kernel, data::InfectionLayer, layout::ContactPairsLayout;
                                      external_hazard = 0.0,
                                      susceptibility = nothing) -> Vector{<:Real}
    pairwise_surv_loglik_by_component(kernel, data::InfectionLayer;
                                      external_hazard = 0.0,
                                      susceptibility = nothing) -> Vector{<:Real}

[`pairwise_surv_loglik`](@ref) split by household (or by connected part of a
contact network): entry `c` is the log-likelihood of group `c` of `layout`,
and `sum(pairwise_surv_loglik_by_component(...)) == pairwise_surv_loglik(...)`.
`layout.component` gives each person's group and `layout.ncomponents` their
number.

A group containing an infected person whom no possible infector can explain
gets `-Inf`, as does the total, but the other groups keep their finite values.
A sampler that imputes infection times one household at a time can therefore
accept or reject each proposal on its own entry without rebuilding the layout.

The arguments are as in [`pairwise_surv_loglik`](@ref); see also
[`PairwiseReduction`](@ref) for other groupings.
"""
function pairwise_surv_loglik_by_component(
        kernel, data::InfectionLayer, layout::ContactPairsLayout;
        external_hazard = 0.0, susceptibility = nothing
    )
    reduction = _ByComponent(layout.component, layout.ncomponents)
    return pairwise_reduce(
        reduction, kernel, data, layout; external_hazard, susceptibility
    )
end

function pairwise_surv_loglik_by_component(
        kernel, data::InfectionLayer; external_hazard = 0.0,
        susceptibility = nothing
    )
    layout = compile_contact_pairs(data; external_hazard)
    return pairwise_surv_loglik_by_component(kernel, data, layout; external_hazard, susceptibility)
end

# ── Local evaluation ─────────────────────────────────────────────────

"""
    pairwise_affected_hosts(layout::ContactPairsLayout, j::Integer) -> Vector{Int}

Person `j` and every susceptible `j` could have infected: the people whose
terms change when `j`'s times change.
"""
function pairwise_affected_hosts(layout::ContactPairsLayout, j::Integer)
    1 <= j <= layout.nhosts ||
        throw(ArgumentError("host $j is outside the $(layout.nhosts) hosts of the layout"))
    rows = view(layout.infector_rows, layout.infector_ptr[j]:(layout.infector_ptr[j + 1] - 1))
    return unique!(vcat(Int(j), layout.sus[rows]))
end

_population_hazard(::Any) = false
_population_hazard(::MassActionHazard) = true
_population_hazard(s::SumHazard) = any(_population_hazard, s.sources)

"""
    pairwise_surv_loglik_hosts(kernel, data::InfectionLayer, layout::ContactPairsLayout,
                               hosts; external_hazard = 0.0,
                               susceptibility = nothing) -> Real

The part of [`pairwise_surv_loglik`](@ref) contributed by `hosts`. The result
is `-Inf` if any of `hosts` is infected and nothing can explain it. When
person `j`'s times change, the change in log-likelihood is the sum over
[`pairwise_affected_hosts`](@ref)`(layout, j)` after the change minus before:

```julia
hosts = pairwise_affected_hosts(layout, j)
before = pairwise_surv_loglik_hosts(kernel, data, layout, hosts)
data.infection_time[j] = proposal   # with the infectious and removal times that move with it
after = pairwise_surv_loglik_hosts(kernel, data, layout, hosts)
```

The arguments are as in [`pairwise_surv_loglik`](@ref), except that a
[`MassActionHazard`](@ref) is refused.
"""
function pairwise_surv_loglik_hosts(
        kernel, data::InfectionLayer, layout::ContactPairsLayout, hosts;
        external_hazard = 0.0, susceptibility = nothing
    )
    _population_hazard(external_hazard) && throw(
        ArgumentError(
            "a mass-action external_hazard depends on every infectious window, so " *
                "its terms cannot be evaluated for some hosts alone; use pairwise_surv_loglik"
        )
    )
    hosts = unique(hosts)
    all(j -> 1 <= j <= layout.nhosts, hosts) ||
        throw(ArgumentError("hosts must lie in 1:$(layout.nhosts)"))
    extsrc, tfollow, T = _pairwise_setup(kernel, data, layout, external_hazard, hosts)
    mixtures = _host_mixtures(susceptibility, data, hosts)
    positions = [layout.sus_position[j] for j in hosts if layout.sus_position[j] > 0]
    scalings = _infector_scalings(susceptibility, data, layout, positions)
    T = promote_type(T, _mixtures_partype(mixtures), _scalings_partype(scalings))
    return _pairwise_surv_loglik_hosts(
        kernel, extsrc, data, layout, tfollow, hosts, T, mixtures, scalings
    )
end

"""
    pairwise_surv_loglik_change(kernel, data::InfectionLayer, layout::ContactPairsLayout,
                                j::Integer, time::Real; condition_on = RecruitedIndex(),
                                external_hazard = 0.0, susceptibility = nothing) -> Real

The change in [`pairwise_surv_loglik`](@ref) when person `j`'s infection time
moves to `time`. `j`'s infectious and removal times shift by the same amount;
times in `data.host_times` stay. `data` is left as it was. The result is `-Inf`
when the move makes the data impossible and `Inf` when it makes impossible data
possible.

`layout` is the one built for `data` before the move, with the same
`condition_on` and `external_hazard`. If the move changes which person in `j`'s
group a rule such as [`EarliestInfected`](@ref) conditions on, rebuild `layout`
with [`compile_contact_pairs`](@ref) once the move is accepted. The other
arguments are as in [`pairwise_surv_loglik_hosts`](@ref).
"""
function pairwise_surv_loglik_change(
        kernel, data::InfectionLayer, layout::ContactPairsLayout, j::Integer, time::Real;
        condition_on::ConditionOn = RecruitedIndex(), external_hazard = 0.0,
        susceptibility = nothing
    )
    1 <= j <= layout.nhosts ||
        throw(ArgumentError("host $j is outside the $(layout.nhosts) hosts of the layout"))
    old = data.infection_time[j]
    (isnan(old) || !isfinite(time)) && throw(
        ArgumentError("person $j needs an infection time and a finite new time")
    )
    original = (old, data.infectious_time[j], data.removal_time[j])
    δ = time - old
    shifted = (time, original[2] + δ, original[3] + δ)
    function set!(times)
        data.infection_time[j], data.infectious_time[j], data.removal_time[j] = times
        return nothing
    end
    evaluate(lay, hosts) = pairwise_surv_loglik_hosts(
        kernel, data, lay, hosts; external_hazard, susceptibility
    )
    local before, after
    try
        members = condition_on isa RecruitedIndex ? Int[] :
            findall(==(layout.component[j]), layout.component)
        conditioned_after = _conditioned_members(condition_on, data, members, shifted, set!)
        set!(original)
        moved = !isempty(members) &&
            _conditioned_members(condition_on, data, members, original, set!) != conditioned_after
        before = evaluate(layout, moved ? members : pairwise_affected_hosts(layout, j))
        set!(shifted)
        after = if moved
            evaluate(compile_contact_pairs(data; external_hazard, condition_on), members)
        else
            evaluate(layout, pairwise_affected_hosts(layout, j))
        end
    finally
        set!(original)
    end
    return after == -Inf ? oftype(after - before, -Inf) : after - before
end

# The members of a group that `rule` conditions on, with `j`'s times set to `times`.
function _conditioned_members(rule::ConditionOn, data, members, times, set!)
    set!(times)
    return members[condition_mask(rule, data)[members]]
end

function _conditioned_members(::EarliestInfected, data, members, times, set!)
    set!(times)
    best, host = Inf, 0
    for i in members
        t = data.infection_time[i]
        if !isnan(t) && (host == 0 || t < best)
            best, host = t, i
        end
    end
    return [host]
end

function _pairwise_surv_loglik_hosts(
        kernel, extsrc, data, layout, tfollow, hosts, ::Type{T}, mixtures, scalings = nothing
    ) where {T}
    reduction = _TotalLogLik()
    totals = _GroupTotals(reduction, T)
    positions = Int[]
    for j in hosts
        g = layout.sus_position[j]
        if g > 0
            push!(positions, g)
        elseif insorted(j, layout.no_rows)
            tj = data.infection_time[j]
            (isnan(tj) || tj > tfollow) || return T(-Inf)
        end
    end
    totals = _pairwise_susceptibles(
        reduction, kernel, extsrc, data, layout, tfollow, totals, mixtures,
        _removal_gaps(data), positions, scalings
    )
    return _result(reduction, totals)
end
