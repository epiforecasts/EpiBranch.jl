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
# alone, because an AD dual at -Inf can hold NaN partials and so compare unequal.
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
an [`InfectionLayer`](@ref), for example from `household_infections` or
`network_infections`. The likelihood sums over who infected whom, so the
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
from the record's `host_times`, which `household_infections` and
`network_infections` record for a model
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
data = household_infections(simulate(truth; rng = StableRNG(3)), truth)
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
