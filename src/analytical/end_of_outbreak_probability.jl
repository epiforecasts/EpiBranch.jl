# ── End-of-outbreak probability ─────────────────────────────────────
#
# π(τ; R, k, generation_time) is the probability that a single case causes
# no further cases, given `τ` time has elapsed since it occurred. Used as a
# per-case `is_finished` weight in the real-time chain-size mixture
# likelihood (see `loglikelihood(::ChainSizes, ::Distribution)`); exact for a
# whole cluster only when every other case in it can no longer transmit
# (for example a cluster of one). The vector method below combines the
# per-case values, each raised to a power that reflects how many secondary
# cases it is already known to have caused, into the probability for the
# whole cluster.
#
# Closed form for full reporting (`ρ = 1`):
#
#   π(τ; R, k, G) = ((k + R · (1 − S(τ))) / (k + R))^k
#
# with `S(τ) = ccdf(generation_time, τ)`. Reduces to the offspring
# zero-probability `G(0) = (k/(k+R))^k` at `τ = 0` and tends to 1 as
# `τ → ∞`. Reference: Thompson, Morgan & Jalava, *Phil Trans B* 2019,
# in the per-case Markov-property reduction at the most recent
# observed case.
#
# Also assumes no reporting delay: every case infected before the evaluation
# date is already known.
#
# Under-reporting (`ρ < 1`) needs the full Volterra recursion for the
# per-case η(τ) and is not implemented here.

"""
    end_of_outbreak_probability(R, k, generation_time::Distribution, τ::Real)

Probability that a single case causes no further cases, given that it was
`τ` days ago. `τ` is measured on the same scale as `generation_time`: from
the case's infection for a generation time, or from its onset if you pass a
serial interval instead. Assumes `NegBin(R, k)` offspring, a generation time
distribution `generation_time` (days) and that every case is reported without
delay: every case infected before the evaluation date is already known.
Following Thompson, Morgan & Jalava (2019, Phil Trans B), it is

    ((k + R · (1 − S(τ))) / (k + R))^k

where `S(τ)` is the probability that a generation time exceeds `τ`. It rises
from the probability of a case infecting nobody at `τ = 0` towards 1 as `τ`
grows.

This is a per-case probability. It is the probability that a whole cluster is
over only when the other cases in the cluster can no longer transmit either,
for example a cluster of one case, or one where `τ` is measured from its
earliest rather than its most recent case. For a cluster of several cases
still capable of transmitting, pass every case's own `τ` to the vector method
below, which combines them properly. Using this method with only the most
recent case's `τ` overstates the probability that the cluster is over.

With a reporting delay, a cluster that looks quiet for `τ` days may already
hold an infected case that has not been reported yet. The result then
overstates the probability that the cluster is over. Measure `τ` to the last date by which
reports are complete, or simulate.

Use it as `prob_concluded` in `loglikelihood(::ChainSizes, ...)` or
[`chain_size_distribution`](@ref) for real-time cluster data, where some
clusters may still be growing. The resulting mixture approximates the exact
probability of the data. Because `π` depends on `R` and `k`, recompute it from
the current parameters inside a fit; see `loglikelihood` for
`ChainSizes`.

# Examples

```julia
# 14 days since the last case, generation time with mean 6 days
end_of_outbreak_probability(0.8, 0.5, Gamma(2.0, 3.0), 14.0)
```
"""
function end_of_outbreak_probability(R::Real, k::Real, generation_time::Distribution, τ::Real)
    R >= 0 || throw(ArgumentError("R must be non-negative, got $R"))
    k > 0 || throw(ArgumentError("k must be positive, got $k"))
    isinf(k) && return end_of_outbreak_probability(Poisson(Float64(R)), generation_time, τ)
    isinf(τ) && return one(float(R))
    τ <= zero(τ) && return (k / (k + R))^k
    S = ccdf(generation_time, τ)
    return ((k + R * (one(S) - S)) / (k + R))^k
end

"""
    end_of_outbreak_probability(offspring::NegativeBinomial, generation_time, τ)
    end_of_outbreak_probability(offspring::Poisson, generation_time, τ)

End-of-outbreak probability with the offspring distribution given directly,
such as `NegBin(0.8, 0.5)` or `Poisson(0.8)`. For Poisson offspring (no
superspreading) it is `exp(−R · S(τ))`.
"""
function end_of_outbreak_probability(
        offspring::NegativeBinomial, generation_time::Distribution,
        τ::Real
    )
    return end_of_outbreak_probability(mean(offspring), offspring.r, generation_time, τ)
end

function end_of_outbreak_probability(offspring::Poisson, generation_time::Distribution, τ::Real)
    R = mean(offspring)
    isinf(τ) && return one(float(R))
    τ <= zero(τ) && return exp(-R)
    S = ccdf(generation_time, τ)
    return exp(-R * S)
end

"""
    end_of_outbreak_probability(model::BranchingProcess, τ)
    end_of_outbreak_probability(spec::ModelSpec, τ)

End-of-outbreak probability using the offspring and generation time
distributions of a `BranchingProcess`, `τ` days after the most recent case.
`τ` is measured on the same scale as the generation time: from that case's
infection, or from its onset if the model's kernel is a serial interval.

This assumes every case is reported with no delay between infection and
report. With a reporting delay it overstates the probability that the outbreak
is over; measure `τ` to the last date by which reports are complete, or
simulate. Under-reporting (a [`Reporting`](@ref) step with a probability below
1) needs the recursion of Thompson, Morgan & Jalava
(2019), which is not implemented, and gives an error; use a model that reports
every case for the full-reporting value. A model whose offspring law is
reshaped (a finite `population_size`, an infectiousness window with `until`,
or `transmission_traits` away from their neutral values) has no closed form
and also gives an error that points to simulation.

A `ModelSpec`, or a process that stores its own interventions, has them applied through [`EpiBranch.analytic_offspring_effect`](@ref).
"""
function end_of_outbreak_probability(model::Union{BranchingProcess, ModelSpec}, τ::Real)
    # Refuse under per-case under-reporting rather than silently using
    # the bare offspring: makes the missing `ρ < 1` case discoverable.
    _eoo_assert_full_reporting(observation(model), progression(model), attributes(model))
    off = _unreshaped_single_type_offspring(model, "end_of_outbreak_probability(model, τ)")
    gt = _single_kernel(model)
    _single_calendar(model) === nothing || throw(
        ArgumentError(
            "end_of_outbreak_probability(model, τ) reads the window's generation time " *
                "directly and is not aware of a calendar scaling it; simulate a model that " *
                "needs one instead."
        )
    )
    off = _offspring_through_interventions(model, off)
    return end_of_outbreak_probability(off, gt, τ)
end

function _eoo_assert_full_reporting(obs, progression, attrs)
    ρ = _effective_reporting_probability(progression, attrs)
    (ρ === nothing || ρ >= 1.0) && return nothing
    throw(
        ArgumentError(
            "end_of_outbreak_probability under per-case under-reporting (ρ < 1) " *
                "is not implemented. The closed form here assumes full reporting; " *
                "the ρ < 1 case needs the Volterra recursion of Thompson, Morgan & " *
                "Jalava (2019). Evaluate on a model whose " *
                "`Reporting` step reaches every case (probability 1, from infection or with " *
                "no asymptomatic cases), or has none, to compute the ρ = 1 value."
        )
    )
end

"""
    end_of_outbreak_probability(R, k, gt, τs::AbstractVector)

End-of-outbreak probability for each of several clusters, given the days
since each cluster's most recent case. Returns one value per cluster, ready
to pass as `prob_concluded` to `loglikelihood(::ChainSizes, ...)`. Like the
scalar method, it assumes full reporting with no reporting delay.
"""
function end_of_outbreak_probability(
        R::Real, k::Real, generation_time::Distribution,
        τs::AbstractVector{<:Real}
    )
    return [end_of_outbreak_probability(R, k, generation_time, τ) for τ in τs]
end

"""
    end_of_outbreak_probability(R, k, gt, τs::AbstractVector, secondary_cases::AbstractVector{<:Integer})
    end_of_outbreak_probability(offspring::NegativeBinomial, gt, τs::AbstractVector, secondary_cases::AbstractVector{<:Integer})

Probability that a whole cluster is over, given the time since every one of its
cases (`τs`), each measured on the same scale as `gt`: from the case's
infection for a generation time, or from its onset if you pass a serial
interval instead. It also takes the number of secondary cases each is already
known to have caused (`secondary_cases`). A cluster is over only once none of
its cases transmits again: this is the product, over its cases, of
[`end_of_outbreak_probability`](@ref)`(R, k, gt, τs[i])` raised to the power
`(k + secondary_cases[i]) / k`. Under `NegBin(R, k)` offspring, a case already
known to have caused more secondary cases is more likely to cause further
ones too, so it contributes less to the cluster being over than a case with
the same `τ` and no known onward transmission.

This assumes full reporting with no reporting delay: the listed cases and
`secondary_cases` are taken as complete up to the evaluation date. With a
delay, measure `τs` to the last date by which reports are complete, or
simulate.

Pass `zeros(Int, length(τs))` for `secondary_cases` when the transmission
tree within the cluster is unknown; this reduces to the plain product of the
per-case values,
`prod(end_of_outbreak_probability(R, k, gt, τ) for τ in τs)`.

# Examples

```julia
offspring = NegBin(0.95, 0.18)
gt = Gamma(2.7, 5.7)             # generation time, mean about 15 days
infections = [0.0, 3.0, 5.0, 6.0]  # infection times of four cases
t = 10.0
τs = t .- infections             # time since each case's infection
secondary_cases = [2, 1, 0, 0]   # case 1 infected two, case 2 one
end_of_outbreak_probability(offspring, gt, τs, secondary_cases)
```
"""
function end_of_outbreak_probability(
        R::Real, k::Real, generation_time::Distribution,
        τs::AbstractVector{<:Real}, secondary_cases::AbstractVector{<:Integer}
    )
    length(secondary_cases) == length(τs) || throw(
        ArgumentError(
            "secondary_cases must have the same length as τs " *
                "($(length(τs))); got $(length(secondary_cases))"
        )
    )
    all(>=(0), secondary_cases) ||
        throw(ArgumentError("secondary_cases must be non-negative"))
    # With Poisson offspring (k = Inf) the cases already caused say nothing
    # about further ones, so the exponent is 1.
    power(a) = isinf(k) ? 1.0 : (k + a) / k
    return prod(
        end_of_outbreak_probability(R, k, generation_time, τ)^power(a)
            for (τ, a) in zip(τs, secondary_cases)
    )
end

function end_of_outbreak_probability(
        offspring::NegativeBinomial, generation_time::Distribution,
        τs::AbstractVector{<:Real}, secondary_cases::AbstractVector{<:Integer}
    )
    return end_of_outbreak_probability(
        mean(offspring), offspring.r, generation_time, τs, secondary_cases
    )
end

"""
    end_of_outbreak_inputs(df::AbstractDataFrame, at::Date; date = :date_onset,
                           id = :id, parent_id = :parent_id)
    end_of_outbreak_inputs(state::SimulationState, at::Real; by = _onset_or_infection)

The days since onset of each case and the number of secondary cases each has
caused by the date `at`, as `(; τs, secondary_cases)`, the two vectors the
cluster method of [`end_of_outbreak_probability`](@ref) takes. Cases with a
date after `at`, and those with a `missing` date, are not yet observed and
are left out, together with the secondary cases they would add to their
infector's count. Select the rows of one cluster, for example by `chain_id`,
before calling it to get the inputs for that cluster.

For a `SimulationState`, `at` is a time in days from simulation day 0 and `by`
selects the time as in [`weekly_incidence`](@ref), either a [`TransitionCount`](@ref) or a function of the case.

# Examples

```julia
inputs = end_of_outbreak_inputs(linelist(state), Date(2020, 3, 1))
end_of_outbreak_probability(NegBin(0.8, 0.5), Gamma(2.0, 3.0), inputs.τs, inputs.secondary_cases)
```
"""
function end_of_outbreak_inputs(
        df::AbstractDataFrame, at::Date; date::Symbol = :date_onset,
        id::Symbol = :id, parent_id::Symbol = :parent_id
    )
    observed = findall(d -> !ismissing(d) && Date(d) <= at, df[!, date])
    ids = df[observed, id]
    secondary_cases = Dict{eltype(ids), Int}(i => 0 for i in ids)
    for p in df[observed, parent_id]
        (ismissing(p) || !haskey(secondary_cases, p)) && continue
        secondary_cases[p] += 1
    end
    τs = [Float64(Dates.value(at - Date(d))) for d in df[observed, date]]
    return (; τs, secondary_cases = [secondary_cases[i] for i in ids])
end

function end_of_outbreak_inputs(state::SimulationState, at::Real; by::Union{TransitionCount, Function} = _onset_or_infection)
    cases = [ind for ind in individuals(state) if is_infected(ind)]
    times = [_case_time(by, ind) for ind in cases]
    observed = findall(t -> isfinite(t) && t <= at, times)
    secondary_cases = Dict(cases[i].id => 0 for i in observed)
    for i in observed
        haskey(secondary_cases, cases[i].parent_id) && (secondary_cases[cases[i].parent_id] += 1)
    end
    return (;
        τs = Float64[at - times[i] for i in observed],
        secondary_cases = [secondary_cases[cases[i].id] for i in observed],
    )
end
