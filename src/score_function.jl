# ── Score-function gradients of simulated outcomes ───────────────────
#
# For a fixed-population model whose infection record has an exact
# likelihood, d/dθ E[f] = E[f · d/dθ log p(record; θ)]. The likelihood is the
# one `loglikelihood` already evaluates, so the engine is unchanged.

# The infection record `loglikelihood` scores for a simulated outbreak.
_infection_record(state, model::ModelSpec{<:NetworkProcess}) = network_infections(state, model)
_infection_record(state, model::ModelSpec{<:HouseholdProcess}) = household_infections(state, model)

# The gradient of `f` at `θ`. The method lives in `ext/EpiBranchForwardDiffExt.jl`.
function _loglik_gradient(f, θ)
    throw(
        ArgumentError(
            "score_gradient differentiates the likelihood with ForwardDiff.jl; " *
                "load it with `using ForwardDiff`."
        )
    )
end

"""
    score_gradient(build, θ, outcome; n_runs = 1000, seed = 1, kwargs...)

Estimate the gradient with respect to `θ` of the expected value of `outcome`
over simulations of a network or household model, by the score-function
estimator: the mean of `outcome(state)` times the gradient of the
log-likelihood of the simulated infection record. Unlike a pathwise derivative
of one simulation, it holds for outcomes that jump when who infects whom
changes, such as final size or whether an outbreak is contained.

`build(θ)` returns a `ModelSpec` of a `NetworkProcess` or `HouseholdProcess`
for which [`infection_likelihood_compatible`](@ref) holds, otherwise
`loglikelihood` throws. `outcome(state)` returns a real number from a
simulated state. `kwargs` go to `simulate`, such as `n_initial` or `max_time`.
Needs `ForwardDiff` loaded.

Run `i` uses the random number generator `Xoshiro(seed + i)`, so the same
`seed` gives common random numbers at every `θ`: finite differences of the
mean outcome at nearby `θ` are then far less noisy. Each component has a
control variate, a baseline subtracted from `outcome` before it is multiplied
by that component of the score, chosen to minimise the variance. The score has
mean zero, so this leaves the estimate consistent.

Returns a named tuple with `gradient`, its standard error `stderr`, the mean
`outcome` as `value`, and the per-run `outcomes` and `scores` (a runs by
parameters matrix).
"""
function score_gradient(
        build, θ::AbstractVector{<:Real}, outcome;
        n_runs::Integer = 1000, seed::Integer = 1, kwargs...
    )
    n_runs >= 2 || throw(ArgumentError("n_runs must be at least 2"))
    θ = float.(θ)
    model = build(θ)
    model isa ModelSpec || throw(ArgumentError("build(θ) must return a ModelSpec"))
    outcomes = Vector{Float64}(undef, n_runs)
    scores = Matrix{Float64}(undef, n_runs, length(θ))
    for i in 1:n_runs
        state = simulate(model; rng = Random.Xoshiro(seed + i), kwargs...)
        data = _infection_record(state, model)
        outcomes[i] = outcome(state)
        scores[i, :] = _loglik_gradient(t -> loglikelihood(data, build(t)), θ)
    end
    gradient = similar(θ)
    stderr = similar(θ)
    for j in eachindex(θ)
        s = @view scores[:, j]
        denominator = sum(abs2, s)
        baseline = denominator > 0 ? sum(outcomes .* abs2.(s)) / denominator : 0.0
        terms = (outcomes .- baseline) .* s
        gradient[j] = sum(terms) / n_runs
        stderr[j] = sqrt(sum(abs2, terms .- gradient[j]) / (n_runs - 1) / n_runs)
    end
    return (; gradient, stderr, value = sum(outcomes) / n_runs, outcomes, scores)
end
