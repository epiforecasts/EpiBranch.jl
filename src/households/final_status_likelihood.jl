# ── Likelihood of final statuses, with no infection times ────────────
#
# A household study that only follows up who was ever infected, not when,
# still has a closed-form likelihood when the community hazard and the
# within-household kernel act independently across people and pairs (Ball
# 1986): a community contact reaches each person on its own, and an
# infector's contact with each household-mate over its infectious window
# either infects them or does not, independently of every other pair. The final
# infected set is then the set reachable, through those independent edges,
# from whoever the community reaches directly.

"""
    HouseholdFinalStatuses(status; host_times = (;))

Who in each household was ever infected by the end of follow-up, with no
infection times at all: one entry per person, in the same order as a
`HouseholdProcess`'s members (as `household_of` numbers them). `true` for
someone infected by the end of follow-up, `false` for someone who was not,
`missing` for someone whose status was not recorded. Pass it to
`loglikelihood` with a [`HouseholdProcess`](@ref) or `ModelSpec` to evaluate its likelihood
under the community hazard and within-household kernel (Ball 1986).

`host_times` is a named tuple of per-person vectors that a community hazard
`rate` of the form `(j, person) -> rate` reads as `person.state`.
"""
struct HouseholdFinalStatuses{H <: NamedTuple}
    status::Vector{Union{Bool, Missing}}
    host_times::H
end

function HouseholdFinalStatuses(status::AbstractVector; host_times = (;))
    host_times isa NamedTuple ||
        throw(ArgumentError("host_times must be a named tuple of per-person vectors"))
    all(length(v) == length(status) for v in values(host_times)) || throw(
        ArgumentError("host_times must have one entry per person ($(length(status)))")
    )
    return HouseholdFinalStatuses(convert(Vector{Union{Bool, Missing}}, status), host_times)
end

Base.length(d::HouseholdFinalStatuses) = length(d.status)

host_times(d::HouseholdFinalStatuses) = d.host_times

# One person's own trait value: a number shared by everyone, or a vector with
# one entry per person (as `HouseholdProcess`'s `external_hazard` is either).
_trait_value(x::Real, ::Int) = x
_trait_value(x::AbstractVector, j::Int) = x[j]

function _check_trait_length(x::AbstractVector, n::Int, name::String)
    length(x) == n || throw(
        ArgumentError("$name must have one entry per person ($n), got $(length(x))")
    )
    return nothing
end
_check_trait_length(::Real, ::Int, ::String) = nothing

# The within-household kernel between a specific ordered pair, for a shared
# distribution or a covariate function `(infector, susceptible) -> Distribution`,
# as `_rowkernel` reads a row's kernel for the pairwise survival likelihood. A
# `PairKernel` needs infection times and host state that a final-status
# likelihood, with no infection times at all, has no way to supply.
_pair_escape_kernel(k::ContinuousUnivariateDistribution, ::Int, ::Int) = k
_pair_escape_kernel(k, i::Int, j::Int) = k(i, j)
function _pair_escape_kernel(::PairKernel, ::Int, ::Int)
    throw(
        ArgumentError(
            "loglikelihood(::HouseholdFinalStatuses, ...) needs a shared or " *
                "(infector, susceptible) -> Distribution kernel; a PairKernel reads " *
                "infection times and host state that final statuses alone do not carry"
        )
    )
end

# The probability that person `j` escapes the community hazard over `community_end`,
# with their own susceptibility as the rate multiplier (as `_ext_draw` applies
# it to a community introduction, with no infectiousness term because there is
# no infector): 1 when they face no hazard at all. This uses `logccdf` because
# every prepared hazard defines it, including calendar-scaled kernels.
function _community_escape(external_hazard, j::Int, community_end::Real, susceptibility::Real)
    d = community_introduction_law(external_hazard, j)
    d === nothing && return 1.0
    return exp(susceptibility * Float64(logccdf(d, community_end)))
end

# The probability that every person in the set `B` escapes infector `i` over its
# infectious window. All of `i`'s contacts share one window. For a random
# window the joint escape is therefore the expectation of the product over `B`,
# which is larger (by Jensen's inequality) than the product of each pair's own
# expectation. `kernels[j]` and `mults[j]` are the kernel and the combined
# infectiousness-susceptibility multiplier for the pair (`i`, `j`).
function _set_escape(kernels, mults, B::Int, window::Real)
    acc = 1.0
    b = B
    while b != 0
        j = trailing_zeros(b) + 1
        b &= b - 1
        acc *= Float64(ccdf(kernels[j], window))^mults[j]
    end
    return acc
end
function _set_escape(kernels, mults, B::Int, window::UnivariateDistribution)
    B == 0 && return 1.0
    # Integrating over the window's quantiles keeps the range bounded whatever
    # the window distribution is.
    return Float64(
        first(
            quadgk(
                u -> _set_escape(kernels, mults, B, quantile(window, u)), 0.0, 1.0;
                rtol = 1.0e-12, atol = 0.0
            )
        )
    )
end
# Exponential kernels over an exponential window: the escape is the window's
# Laplace transform at the summed rate of the contacts.
function _set_escape(
        kernels::AbstractVector{<:Exponential}, mults, B::Int, window::Exponential
    )
    B == 0 && return 1.0
    total = 0.0
    b = B
    while b != 0
        j = trailing_zeros(b) + 1
        b &= b - 1
        total += mults[j] * rate(kernels[j])
    end
    return rate(window) / (rate(window) + total)
end

# `E[i, B + 1]`: the escape of the set `B` from infector `i`, for every set not
# containing `i`.
#
# The escape depends only on the kernels and multipliers of the pairs in `B`, so
# `cache` shares it between sets, infectors and households with the same ones,
# which with one kernel is just the size of `B`. A random window makes each
# evaluation an integral.
function _escape_table(kernels, mults, window, n::Int, cache::AbstractDict = Dict())
    E = ones(Float64, n, 1 << n)
    for i in 1:n, B in 1:((1 << n) - 1)
        (B >> (i - 1)) & 1 == 1 && continue
        key = [(kernels[i, j], mults[i, j]) for j in 1:n if (B >> (j - 1)) & 1 == 1]
        E[i, B + 1] = get!(cache, key) do
            _set_escape(view(kernels, i, :), view(mults, i, :), B, window)
        end
    end
    return E
end

# ∏_{i ∈ A} E[i, B]: each infector in `A` has its own window, and their escapes
# multiply.
function _cross_escape(E::Matrix{Float64}, A::Int, B::Int)
    acc = 1.0
    a = A
    while a != 0
        i = trailing_zeros(a) + 1
        a &= a - 1
        acc *= E[i, B + 1]
    end
    return acc
end

function _status_mask(statuses::AbstractVector, value)
    mask = 0
    for (k, s) in enumerate(statuses)
        s === value && (mask |= 1 << (k - 1))
    end
    return mask
end

# Concrete element type where every kernel shares one, so the Exponential
# fast path can dispatch.
function _narrow(k::Matrix{Any})
    off = [k[i, j] for i in axes(k, 1), j in axes(k, 2) if i != j]
    (isempty(off) || !allequal(typeof.(off))) && return k
    for i in axes(k, 1)
        k[i, i] = first(off)
    end
    return convert(Matrix{typeof(first(off))}, k)
end

# The log-likelihood of one household's final statuses: the per-pair household
# escape table `E` (`E[i, B + 1]`, the probability infectious case `i` never
# infects anyone in the set `B` over its window) and per-person community
# escape probabilities `pi_esc` determine, for every subset of the household, the
# probability that exactly that subset is who ends up infected (Ball 1986);
# summing those probabilities over every subset consistent with `statuses`
# gives the probability of what was actually observed.
function _household_final_status_loglik(
        E::Matrix{Float64}, pi_esc::Vector{Float64}, statuses::AbstractVector
    )
    n = length(pi_esc)
    full = (1 << n) - 1

    # `piProd[mask + 1]`: the probability that every person in `mask` escapes
    # the community hazard, built up one person at a time from smaller masks.
    piProd = Vector{Float64}(undef, full + 1)
    piProd[1] = 1.0
    for mask in 1:full
        lowbit = mask & -mask
        piProd[mask + 1] = piProd[(mask ⊻ lowbit) + 1] * pi_esc[trailing_zeros(mask) + 1]
    end

    # `f[A + 1]`: the probability that exactly `A` ends up infected. Nobody
    # outside `A` being infected from the community or by `A` has probability
    # `piProd[Ac] * ∏_{i ∈ A} E[i, Ac]`, and it splits over the set `c ⊆ A` that
    # is actually infected: the members of `A` not in `c` are uninfected, but
    # their windows must still leave `Ac` alone, independently of everything
    # about `c`. Unlike multiplying the probability that `c` is infected by the
    # probability that it infects nobody outside, this is exact for a random
    # window, where both depend on the same windows (Ball 1986).
    f = Vector{Float64}(undef, full + 1)
    for A in 0:full
        Ac = full ⊻ A
        acc = piProd[Ac + 1] * _cross_escape(E, A, Ac)
        c = A
        while c != 0
            c = (c - 1) & A
            acc -= f[c + 1] * _cross_escape(E, A ⊻ c, Ac)
        end
        f[A + 1] = max(0.0, acc)
    end

    infected_mask = _status_mask(statuses, true)
    uninfected_mask = _status_mask(statuses, false)
    unknown_mask = full ⊻ infected_mask ⊻ uninfected_mask

    # Every final set consistent with what was observed: the known infected,
    # together with any subset of the unknown members.
    total = 0.0
    s = unknown_mask
    while true
        A = infected_mask | s
        total += f[A + 1]
        s == 0 && break
        s = (s - 1) & unknown_mask
    end
    return log(total)
end

"""
    loglikelihood(data::HouseholdFinalStatuses, model::HouseholdProcess;
                  window, susceptibility = 1.0, infectiousness = 1.0) -> Float64
    loglikelihood(data::HouseholdFinalStatuses, model::ModelSpec{<:HouseholdProcess};
                  susceptibility = 1.0, infectiousness = 1.0, host_times = (;)) -> Float64

Log-likelihood of a household study's final statuses (who in each household
was ever infected by the end of follow-up, with `missing` for anyone not
followed up) under `model`'s community hazard and within-household kernel,
with no infection times observed at all.

`data.status` holds one entry per person, in the same order as `model`'s
members (as `household_of` numbers them): `true` for someone infected by the
end of follow-up, `false` for someone who was not, `missing` for someone whose
status was not recorded. `window` is the length of every case's infectious
period, a fixed number or a distribution, as [`household_final_size`](@ref)'s
`window` is. For a `ModelSpec`, it instead comes from the progression, as
[`household_offspring`](@ref)'s exact calculation reads it, and reading it
that way fails the same way theirs does: with more than one delay closing the
infectious period, or a probability gate on the way there.

`susceptibility` and `infectiousness` give each person's own multiplier on the
rate of infection they face and cause, a number shared by everyone or a vector
with one entry per person, exactly as [`HouseholdProcess`](@ref) reads them
from its own population in simulation. Neither is read from `model`'s own
`attributes`: an attribute builder such as [`transmission_traits`](@ref) sets
these multipliers for a simulation, but this likelihood ignores
`model.attributes` entirely. Pass the multipliers it would have set directly
through these keywords instead.

For a `ModelSpec`, the interventions of the model multiply each person's
susceptibility and infectiousness, read from the per-person event times in
`host_times` (such as `(immunity_time = [...],)`, `missing` for a person without
one). An effect counts only when it is constant and in place from the start of
follow-up. Any other effect, and any intervention that changes the infectious
window, such as isolation, is refused.

`model` needs an [`IntroductionHazard`](@ref) with a finite `until`: without
one, nothing seeds a household's outbreak at all, because every household here
starts from scratch rather than from a fixed set of index cases.

# Calculation

A community contact reaches each susceptible independently over the hazard's `until`,
and an infectious case's contact with each household-mate over the window
either happens or not, independently of every other such contact (Ball 1986).
Together these fix, for any subset of a household, the probability that it is
exactly who ends up infected. The probability that nobody outside a subset is
infected from the community or by the subset splits over the subset's own
subsets, which gives a triangular system that is exact for a random `window`
too, where a case's contacts share its window. Solving it for a household of
`n` costs about 3ⁿ;
evaluating the likelihood of `data` sums the resulting probability over every subset consistent
with what was observed, `2^k` of them for `k` members of unknown status.

# Example

```julia
using EpiBranch, Distributions

process = HouseholdProcess([3], Exponential(1 / 0.3); introductions = IntroductionHazard(rate = 0.1, until = 1.0))
data = HouseholdFinalStatuses([true, false, missing])
loglikelihood(data, process; window = 6.0)
```
"""
function Distributions.loglikelihood(
        data::HouseholdFinalStatuses, model::HouseholdProcess;
        window, susceptibility = 1.0, infectiousness = 1.0
    )
    statuses = data.status
    n = length(model.household_of)
    length(statuses) == n || throw(
        ArgumentError("statuses must have one entry per person ($n), got $(length(statuses))")
    )
    _check_trait_length(susceptibility, n, "susceptibility")
    _check_trait_length(infectiousness, n, "infectiousness")
    community_hazard_active(_external_hazard(model)) || throw(
        ArgumentError(
            "loglikelihood(::HouseholdFinalStatuses, ...) needs a community " *
                "`IntroductionHazard`: without one nothing seeds a household's outbreak, " *
                "since every household here starts from scratch rather than from a " *
                "fixed set of index cases"
        )
    )
    check_finite_community_end(_external_hazard(model), _community_end(model))
    hazard = prepare_community_hazard(_external_hazard(model), data)

    ll = 0.0
    escape_cache = Dict{Vector{Tuple{Any, Float64}}, Float64}()
    for mem in model.members
        m = length(mem)
        pi_esc = [
            _community_escape(
                hazard, mem[k], _community_end(model),
                _trait_value(susceptibility, mem[k])
            )
                for k in 1:m
        ]
        kernels = Matrix{Any}(nothing, m, m)
        mults = zeros(Float64, m, m)
        for i in 1:m, j in 1:m
            i == j && continue
            kernels[i, j] = _pair_escape_kernel(model.kernel, mem[i], mem[j])
            mults[i, j] = _trait_value(infectiousness, mem[i]) *
                _trait_value(susceptibility, mem[j])
        end
        E = _escape_table(_narrow(kernels), mults, window, m, escape_cache)
        ll += _household_final_status_loglik(E, pi_esc, view(statuses, mem))
    end
    return ll
end

function _leaves_window(iv)
    iv isa InterventionWrapper && return _leaves_window(wrapped_intervention(iv))
    default = which(infectious_removal_time, Tuple{AbstractIntervention, Individual})
    return which(infectious_removal_time, Tuple{typeof(iv), Individual}) === default
end

_final_status_factor(::Nothing, ::Int, ::String) = 1.0
function _final_status_factor(s::HazardScaling, id::Int, what::String)
    (s.start <= 0 && s.factor isa Real && isinf(s.duration)) && return Float64(s.factor)
    throw(
        ArgumentError(
            "loglikelihood(::HouseholdFinalStatuses, ...) cannot represent the $what " *
                "effect on person $id: final statuses carry no times, so an effect " *
                "counts only when it is in place from the start of follow-up and " *
                "constant (a `HazardScaling` starting at or before 0, with a numeric " *
                "factor and no end)"
        )
    )
end

function _intervention_factors(interventions, n::Int, host_times::NamedTuple)
    for (key, col) in pairs(host_times)
        length(col) == n || throw(
            ArgumentError("host_times[:$key] must have one entry per person ($n), got $(length(col))")
        )
    end
    susceptibility = ones(Float64, n)
    infectiousness = ones(Float64, n)
    for j in 1:n
        host = LayerHost(j, NaN, _LayerHostState(host_times, j))
        components = susceptibility_components(interventions, host)
        if components !== nothing
            (length(components) == 1 && first(components[1]) == 1) || throw(
                ArgumentError(
                    "loglikelihood(::HouseholdFinalStatuses, ...) cannot represent a " *
                        "susceptibility effect on person $j that is a mixture of " *
                        "possible states (as `all_or_nothing_efficacy` below 1 or a " *
                        "distribution for the efficacy gives)"
                )
            )
            susceptibility[j] = _final_status_factor(last(components[1]), j, "susceptibility")
        end
        infectiousness[j] = _final_status_factor(
            infectiousness_scaling(interventions, host), j, "infectiousness"
        )
    end
    return susceptibility, infectiousness
end

function Distributions.loglikelihood(
        data::HouseholdFinalStatuses, model::ModelSpec{<:HouseholdProcess};
        susceptibility = 1.0, infectiousness = 1.0, host_times::NamedTuple = (;)
    )
    for iv in model.interventions
        _leaves_window(iv) && continue
        throw(
            ArgumentError(
                "loglikelihood(::HouseholdFinalStatuses, ...) cannot represent " *
                    "$(nameof(typeof(iv))): it changes the infectious window, and this " *
                    "likelihood needs every case to have the same window. Interventions " *
                    "that act only on susceptibility or infectiousness, such as " *
                    "vaccination, are accepted."
            )
        )
    end
    validate_infection_likelihood(model)
    window = _window_length_law(
        ModelSpec(model.process; progression = model.progression, attributes = model.attributes)
    )
    window === nothing && throw(
        ArgumentError(
            "loglikelihood(::HouseholdFinalStatuses, ...) needs a single fixed-length " *
                "(or fixed-distribution) infectious window; pass `window` directly to " *
                "`loglikelihood(data, model.process; window, ...)` instead, or simplify " *
                "the progression to a single delay out of the infectious state"
        )
    )
    n = length(model.process.household_of)
    _check_trait_length(susceptibility, n, "susceptibility")
    _check_trait_length(infectiousness, n, "infectiousness")
    from_iv_susceptibility, from_iv_infectiousness = _intervention_factors(
        model.interventions, n, host_times
    )
    return loglikelihood(
        data, model.process; window,
        susceptibility = from_iv_susceptibility .* susceptibility,
        infectiousness = from_iv_infectiousness .* infectiousness
    )
end
