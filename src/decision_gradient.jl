_draw_decision(rng, p) = rand(rng, Bernoulli(p)) == 1

# A draw against a probability that is not a risk of the race: the coverage of
# a vaccine, the sensitivity of a test, the probability of a transition. The
# StochasticAD extension records it as a decision of the run.
_draw_below(rng, p) = rand(rng) < p

# Marks a sampled time. The StochasticAD extension refuses a parameter here.
_time_value(x) = x

# A pair's contact time from `open_t`, or later than `close_t` outside the window.
# `best` is the earliest contact the target has been offered so far.
_contact_time(rng, max_time, pair_rng, kernel, m, open_t, close_t, infector_id, target_id, best) =
    open_t + _traits_scaled_draw(pair_rng, kernel, m)

_isolation_delay(iso, rng, individual, reference) = _sample_time(iso.delay, rng, individual)

_constant_threshold(rng, t, constant, parent) = nothing

_time_of_type(::Type{T}) where {T} = T

# A time drawn from a number, a distribution or a function.
_sample_time(x, rng, args...) = _time_value(sample_value(x, rng, args...))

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
for a `θ` that enters through the probability of a discrete decision (the
efficacy of a leaky or all-or-nothing vaccine, the leak of isolation, a tracing
coverage) or through the law of a delay or duration (an isolation or tracing
delay, an incubation period).

`build(θ)` returns a `ModelSpec` and is called with `StochasticAD`
stochastic triples. Each probability the race draws against then has a
derivative. `outcome(state)` returns a real number; `kwargs` go to `simulate`.
Run `i` is seeded with `seed + i`, through a recording generator over
[`CommonRandomNumbers`](@ref), so it is not the run
`simulate(build(θ); rng = Xoshiro(seed + i))` gives. A run is
simulated once with the triples, then once with plain numbers to find its
alternatives, and replayed from the same seed under the alternative of one of
its decisions, which `StochasticAD.propagate` picks in proportion to its
weight. Each run therefore costs three simulations for each parameter in `θ`:
a run with two parameters simulates six times. The global generator of
`StochasticAD`, which draws the alternatives, is seeded for each run and its
state restored afterwards. Needs `StochasticAD` loaded.

Every draw against a probability is a decision: vaccine efficacy and coverage,
test sensitivity, the probability of a transition or of being asymptomatic,
the leak of isolation, tracing coverage. A parameter in the law of a sampled
time is differentiated with the score function of the draw, added to the
estimate of the run. The delay of an `Isolation` is instead differentiated
through each contact of the case, on a `NetworkProcess` with a single intervention,
an isolation with no release or leak. The isolation is recorded after the run, drawn from the delay
given the contacts, so an outcome that reads its time gets no derivative through it. A parameter of the contact kernel of a pair (on a
`NetworkProcess`) is estimated through whether the contact falls inside the
infectious window. This is a decision with the probability the kernel gives.
The kernel needs a differentiable `logccdf` and `invlogccdf`. The window ends
at the earliest contact the person has already been offered, and the derivative
of the time of that contact enters the probability. The estimate omits the
derivative through the contact times themselves, so an outcome that reads a time
has no derivative through it. For a kernel parameter, an `ArgumentError` refuses the
cases where this would bias the estimate: a risk that starts or ends at a time
inside the infectious window (an isolation or quarantine that lapses; one that
ends the window is allowed), contact tracing, ring
vaccination, a capacity limit, a `Scheduled` window, a vaccine that is not in force from time zero (a later
`eligibility_time`, a `delay_to_immunity`, waning or an end to protection), a
time horizon, and a contact drawn again after it was blocked. A time that is
itself a parameter (a delay, a window, a duration) raises an `ArgumentError`,
because the race compares times on their values and would report a zero
derivative. A model on the count-level path raises one too, because it draws
outside the recorder. Pass `stopping_rules`, such as `[MaxTime(20.0)]`, to run
individuals.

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
