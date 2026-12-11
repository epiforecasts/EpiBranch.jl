module EpiBranchStochasticADExt

# `decision_gradient` differentiates through the probability of each discrete
# decision of the race. A run is a pure function of its seed, the parameters and
# the value of each decision, so the alternative of a decision is a rerun from
# the seed with that decision forced, and `propagate` supplies the weights and
# the choice of which alternative to evaluate.

using EpiBranch: EpiBranch, ModelSpec, simulate
using Distributions: Bernoulli
using Random: Random, AbstractRNG, Xoshiro
using StochasticAD: StochasticAD, StochasticTriple

# Wraps the generator of a run and counts its decisions. With triples it keeps
# the draw of each decision whose probability carries a derivative, and in a
# replay it overrides the decisions in `forced`.
mutable struct _Recorder{R <: AbstractRNG, T} <: AbstractRNG
    rng::R
    count::Int
    forced::Dict{Int, Int}
    indices::Vector{Int}
    draws::Vector{T}
end

_Recorder(rng::AbstractRNG, forced = Dict{Int, Int}()) =
    _Recorder(rng, 0, forced, Int[], Any[])

Random.rng_native_52(r::_Recorder) = Random.rng_native_52(r.rng)
Random.rand(r::_Recorder, sp::Random.SamplerType{UInt64}) = rand(r.rng, sp)
Base.copy(r::_Recorder) =
    _Recorder(copy(r.rng), r.count, copy(r.forced), copy(r.indices), copy(r.draws))

# The uniform is consumed whether or not the decision is forced. A replay
# therefore stays on the stream of the original run.
function EpiBranch._draw_decision(rec::_Recorder, p::StochasticTriple)
    rec.count += 1
    draw = rand(rec.rng, Bernoulli(p))
    push!(rec.indices, rec.count)
    push!(rec.draws, draw)
    return StochasticAD.value(draw) == 1
end

function EpiBranch._draw_decision(rec::_Recorder, p::Real)
    rec.count += 1
    hit = rand(rec.rng, Bernoulli(p)) == 1
    forced = get(rec.forced, rec.count, nothing)
    return forced === nothing ? hit : forced == 1
end

EpiBranch._draw_traced(rec::_Recorder, p) = EpiBranch._draw_decision(rec, p)

_value(x::StochasticTriple) = StochasticAD.value(x)
_value(x::Real) = x
_contribution(x::StochasticTriple) = StochasticAD.derivative_contribution(x)
_contribution(::Real) = 0.0

function EpiBranch._decision_run(
        build, θ::AbstractVector{<:Real}, outcome, seed::Integer; kwargs...
    )
    plain_model = build(θ)
    function run(ϑ)
        rec = _Recorder(Xoshiro(seed))
        base = float(outcome(simulate(build(ϑ); rng = rec, kwargs...)))
        isempty(rec.draws) && return base
        draws = identity.(rec.draws)
        indices = rec.indices
        function replay(values)
            forced = Dict(zip(indices, values))
            state = simulate(plain_model; rng = _Recorder(Xoshiro(seed), forced), kwargs...)
            return float(outcome(state))
        end
        return StochasticAD.propagate(replay, draws)
    end
    Random.seed!(StochasticAD.RNG, seed)
    estimates = StochasticAD.stochastic_triple(run, θ)
    return _value(estimates[1]), map(_contribution, estimates)
end

end
