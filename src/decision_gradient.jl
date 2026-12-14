_draw_decision(rng, p) = rand(rng, Bernoulli(p)) == 1

# A draw against a probability that is not a risk of the race: the coverage of
# a vaccine, the sensitivity of a test, the probability of a transition. The
# StochasticAD extension records it as a decision of the run.
_draw_below(rng, p) = rand(rng) < p

# Marks a sampled time. The StochasticAD extension refuses a parameter here.
_time_value(x) = x

# A pair's contact time from `open_t`, or later than `close_t` when it falls
# outside the window. The StochasticAD extension draws a window the pair's
# kernel has a parameter of in two steps: whether the contact is inside, a
# decision, and when.
_contact_time(rng, max_time, pair_rng, kernel, m, open_t, close_t) =
    open_t + _traits_scaled_draw(pair_rng, kernel, m)

# A proposal to a member whose earliest proposal so far is `best`. The
# StochasticAD extension refuses a second proposal to the same member.
_proposal_time(rng, best, t) = _time_value(t)

# A risk compares its start `event_t` and release with the time of a
# transmission. The StochasticAD extension refuses any other than the constant
# `constant` once a contact time carries a derivative.
_constant_threshold(rng, t, constant) = nothing

# The time type of a kernel parameter of type `T`. The StochasticAD extension
# keeps the race in `Float64` for a stochastic triple.
_time_of_type(::Type{T}) where {T} = T

# One run of `decision_gradient`: the outcome and its gradient estimate. The
# method is in the StochasticAD extension.
function _decision_run(build, θ, outcome, seed; kwargs...)
    throw(
        ArgumentError(
            "decision_gradient uses StochasticAD.jl; load it with `using StochasticAD`."
        )
    )
end

_decision_check(build, θ, seed; kwargs...) = nothing

"""
    decision_gradient(build, θ, outcome; n_runs = 1000, seed = 1, kwargs...)

Estimate the gradient with respect to `θ` of the expected value of `outcome`
for a `θ` that enters through the probability of a discrete decision: the
efficacy of a leaky or all-or-nothing vaccine, the leak of isolation, a tracing
coverage. A parameter that also moves a time or a rate gets only the part of
its derivative that goes through the probabilities.

`build(θ)` returns a `ModelSpec` and is called with `StochasticAD`
stochastic triples. Each probability the race draws against then has a
derivative. `outcome(state)` returns a real number; `kwargs` go to `simulate`.
Run `i` is seeded with `seed + i`, through a recording generator, so it is
not the run `simulate(build(θ); rng = Xoshiro(seed + i))` gives. A run is
simulated once with the triples, then once with plain numbers to find its
alternatives, and replayed from the same seed under the alternative of one of
its decisions, which `StochasticAD.propagate` picks in proportion to its
weight. Each run therefore costs three simulations. The global generator of
`StochasticAD`, which draws the alternatives, is seeded for each run and its
state restored afterwards. Needs `StochasticAD` loaded.

Every draw against a probability is a decision: vaccine efficacy and coverage,
test sensitivity, the probability of a transition or of being asymptomatic,
the leak of isolation, tracing coverage. A parameter of a pair's contact kernel
(on a network or in households) is estimated through whether the contact falls
inside the infectious window, which is a decision with the probability the
kernel gives. The kernel needs a differentiable `logccdf` and `invlogccdf`,
as the exponential and Weibull laws have. The estimate leaves out the
derivative of an outcome through the contact times themselves, and an
`ArgumentError` refuses a model where that would bias it: two proposals
competing to infect the same person (so a tree of contacts only), a risk that
starts or ends at a time (isolation, quarantine), contact tracing, ring
vaccination, a capacity limit, a time horizon, and a contact drawn again after
it was blocked. A parameter that reaches any other time (a delay, a window, a
duration) raises an `ArgumentError`, because the race compares times on their
values and would report a zero derivative; so does a model that runs on the
count-level path, which draws outside the recorder. Pass `stopping_rules`, such
as `[MaxTime(20.0)]`, to run individuals.

Returns a named tuple with `gradient`, its standard error `stderr`, the mean
`outcome` as `value`, and the per-run `outcomes` and `contributions` (a runs
by parameters matrix).
"""
function decision_gradient(
        build, θ::AbstractVector{<:Real}, outcome;
        n_runs::Integer = 1000, seed::Integer = 1, kwargs...
    )
    n_runs >= 2 || throw(ArgumentError("n_runs must be at least 2"))
    θ = float.(θ)
    (build(θ) isa ModelSpec) || throw(ArgumentError("build(θ) must return a ModelSpec"))
    _decision_check(build, θ, seed; kwargs...)
    outcomes = Vector{Float64}(undef, n_runs)
    contributions = zeros(n_runs, length(θ))
    for i in 1:n_runs
        outcomes[i], contributions[i, :] = _decision_run(build, θ, outcome, seed + i; kwargs...)
    end
    gradient = vec(sum(contributions; dims = 1)) ./ n_runs
    stderr = [
        sqrt(sum(abs2, @view(contributions[:, j]) .- gradient[j]) / (n_runs - 1) / n_runs)
            for j in eachindex(θ)
    ]
    return (; gradient, stderr, value = sum(outcomes) / n_runs, outcomes, contributions)
end
