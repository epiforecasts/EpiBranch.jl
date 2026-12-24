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

[`household_infections`](@ref) and [`network_infections`](@ref) read a simulated outbreak into an `InfectionLayer`. Each infected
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
effects. Passing `followup_end` to `household_infections` or
`network_infections` evaluates the outbreak as if observation had stopped then.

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
