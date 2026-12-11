_draw_decision(rng, p) = rand(rng, Bernoulli(p)) == 1

# One run of `decision_gradient`: the outcome and its gradient estimate. The
# method is in the StochasticAD extension.
function _decision_run(build, θ, outcome, seed; kwargs...)
    throw(
        ArgumentError(
            "decision_gradient uses StochasticAD.jl; load it with `using StochasticAD`."
        )
    )
end

"""
    decision_gradient(build, θ, outcome; n_runs = 1000, seed = 1, kwargs...)

Estimate the gradient with respect to `θ` of the expected value of `outcome`
for a `θ` that enters through the probability of a discrete decision: the
efficacy of a leaky or all-or-nothing vaccine, the leak of isolation, a tracing
coverage. A parameter that also moves a time or a rate gets only the part of
its derivative that goes through the probabilities.

`build(θ)` returns a `ModelSpec` and is called with `StochasticAD`
stochastic triples, so each probability the race draws against carries its
derivative. `outcome(state)` returns a real number; `kwargs` go to `simulate`.
Run `i` uses `Xoshiro(seed + i)`. A run is simulated once and then replayed
from the same seed under the alternative of one of its decisions, which
`StochasticAD.propagate` picks in proportion to its weight. Needs `StochasticAD`
loaded.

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
