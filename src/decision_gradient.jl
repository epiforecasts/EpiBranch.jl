# The race decides a transmission by drawing against a probability: a leaky
# vaccine, leaky isolation, a trace. A run is a sequence of such draws, and
# the expected outcome changes with a parameter `θ` through the probability of
# each one. Flipping one realised draw and continuing the run gives the
# difference its probability moves the outcome by. The weights are those of
# `Bernoulli(p)` in StochasticAD: `p' / (1 - p)` for a draw that came up 0 with
# `p' > 0`, and `-p' / p` for one that came up 1 with `p' < 0`.

# The gradient of a probability a differentiation backend carries, or `nothing`
# for a plain number.
_dual_partials(::Real) = nothing

# The generator of a run whose probability draws are recorded and, in a replay,
# flipped. It forwards every other draw to `rng`.
mutable struct _DecisionRecorder{R <: Random.AbstractRNG} <: Random.AbstractRNG
    rng::R
    flip::Int
    count::Int
    weights::Vector{Vector{Float64}}
    indices::Vector{Int}
end

_DecisionRecorder(rng::Random.AbstractRNG, flip::Integer = 0) =
    _DecisionRecorder(rng, flip, 0, Vector{Float64}[], Int[])

Random.rng_native_52(r::_DecisionRecorder) = Random.rng_native_52(r.rng)
Random.rand(r::_DecisionRecorder, sp::Random.SamplerType{UInt64}) = rand(r.rng, sp)
Base.copy(r::_DecisionRecorder) = _DecisionRecorder(copy(r.rng), r.flip, r.count, copy(r.weights), copy(r.indices))

# The draw behind a competing risk and a vaccine's all-or-nothing protection;
# the recorder overloads it.
_draw_decision(rng, p) = rand(rng, Bernoulli(p)) == 1

function _draw_decision(rec::_DecisionRecorder, prob)
    rec.count += 1
    p = _plain(prob)
    hit = rand(rec.rng) < p
    if rec.count == rec.flip
        return !hit
    end
    dp = _dual_partials(prob)
    dp === nothing && return hit
    # Only the side of the draw that moves toward the other outcome carries an
    # alternative, so that each term of the derivative is counted once.
    w = hit ? max.(-dp, 0.0) ./ p : max.(dp, 0.0) ./ (1 - p)
    if any(>(0), w)
        push!(rec.indices, rec.count)
        push!(rec.weights, w)
    end
    return hit
end
_draw_traced(rec::_DecisionRecorder, p) = _draw_decision(rec, p)

function _dual_vector(θ)
    throw(
        ArgumentError(
            "decision_gradient differentiates the probabilities with ForwardDiff.jl; " *
                "load it with `using ForwardDiff`."
        )
    )
end

"""
    decision_gradient(build, θ, outcome; n_runs = 1000, replays = 1, seed = 1, kwargs...)

Estimate the gradient with respect to `θ` of the expected value of `outcome`
over simulations, for a `θ` that enters through the probability of a
discrete decision in the race: the efficacy of a leaky vaccine, the leak of
isolation, a tracing coverage, or the efficacy of an all-or-nothing vaccine.
The outcome can jump when a decision changes, which gives a pathwise
derivative of zero.

`build(θ)` returns a `ModelSpec`, and is called with dual numbers so that the
probabilities carry their derivatives. `outcome(state)` returns a real number.
`kwargs` go to `simulate`. Each run is simulated once, and then `replays`
of its realised decisions are drawn with probability proportional to their
weight, flipped, and the run is repeated from the same seed with that decision
changed. The estimate is the weighted change in the outcome. It is unbiased
for a parameter that acts only through such probabilities: a parameter that
also moves a time or a rate, such as an isolation delay, gets only the part of
its derivative that goes through the probabilities. Needs `ForwardDiff` loaded.

Run `i` uses `Xoshiro(seed + i)`, so the same `seed` gives common random
numbers at every `θ`, and a replay shares every draw with its run up to the
flipped decision.

Returns a named tuple with `gradient`, its standard error `stderr`, the mean
`outcome` as `value`, and the per-run `outcomes` and `contributions` (a runs
by parameters matrix).
"""
function decision_gradient(
        build, θ::AbstractVector{<:Real}, outcome;
        n_runs::Integer = 1000, replays::Integer = 1, seed::Integer = 1, kwargs...
    )
    n_runs >= 2 || throw(ArgumentError("n_runs must be at least 2"))
    replays >= 1 || throw(ArgumentError("replays must be at least 1"))
    θ = float.(θ)
    dual_model = build(_dual_vector(θ))
    model = build(θ)
    (dual_model isa ModelSpec && model isa ModelSpec) ||
        throw(ArgumentError("build(θ) must return a ModelSpec"))
    outcomes = Vector{Float64}(undef, n_runs)
    contributions = zeros(n_runs, length(θ))
    for i in 1:n_runs
        rec = _DecisionRecorder(Random.Xoshiro(seed + i))
        base = _plain(outcome(simulate(dual_model; rng = rec, kwargs...)))
        outcomes[i] = base
        isempty(rec.indices) && continue
        total = sum(w -> sum(abs, w), rec.weights)
        total > 0 || continue
        pick_rng = Random.Xoshiro(hash((seed, i)))
        for _ in 1:replays
            pick = _pick_weighted(pick_rng, rec.weights, total)
            replay = _DecisionRecorder(Random.Xoshiro(seed + i), rec.indices[pick])
            changed = _plain(outcome(simulate(model; rng = replay, kwargs...)))
            w = rec.weights[pick]
            contributions[i, :] .+= (total / sum(abs, w) / replays) * (changed - base) .* w
        end
    end
    gradient = vec(sum(contributions; dims = 1)) ./ n_runs
    stderr = [
        sqrt(sum(abs2, @view(contributions[:, j]) .- gradient[j]) / (n_runs - 1) / n_runs)
            for j in eachindex(θ)
    ]
    return (; gradient, stderr, value = sum(outcomes) / n_runs, outcomes, contributions)
end

function _pick_weighted(rng, weights, total)
    target = rand(rng) * total
    acc = 0.0
    for (k, w) in enumerate(weights)
        acc += sum(abs, w)
        target <= acc && return k
    end
    return length(weights)
end
