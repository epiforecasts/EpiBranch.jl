# The gradient held in a probability, or `nothing` for a plain number.
_dual_partials(::Real) = nothing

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
for a `θ` that enters through the probability of a discrete decision: the
efficacy of a leaky or all-or-nothing vaccine, the leak of isolation, a tracing
coverage. A parameter that also moves a time or a rate gets only the part of
its derivative that goes through the probabilities.

`build(θ)` returns a `ModelSpec` and is called with dual numbers;
`outcome(state)` returns a real number; `kwargs` go to `simulate`. Run `i`
uses `Xoshiro(seed + i)`, is simulated once, and is repeated `replays` times
with one realised decision flipped. Needs `ForwardDiff` loaded.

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
            target = rand(pick_rng) * total
            acc = 0.0
            pick = length(rec.weights)
            for (k, wk) in enumerate(rec.weights)
                acc += sum(abs, wk)
                if target <= acc
                    pick = k
                    break
                end
            end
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
