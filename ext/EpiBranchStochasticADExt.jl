module EpiBranchStochasticADExt

# `decision_gradient` differentiates through the probability of each discrete
# decision of the race. A run is a pure function of its seed, the parameters and
# the value of each decision, so the alternative of a decision is a rerun from
# the seed with that decision forced, and `propagate` supplies the weights and
# the choice of which alternative to evaluate.

using EpiBranch: EpiBranch, simulate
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

# Whether a vaccine takes in a person is also a decision of the run. The
# recorder keeps the draw as a decision, so a parameter of the take is
# differentiated through it. A plain run through the generator gets a draw
# that it multiplies by.
EpiBranch._take_draw(rec::_Recorder, p) = EpiBranch._draw_decision(rec, p)

# Every draw against a probability, whichever intervention or attribute makes
# it, is a decision of the run.
EpiBranch._draw_below(rec::_Recorder, p) = EpiBranch._draw_decision(rec, p)

# A triple enters probabilities only. The number type of the state stays
# Float64 because a state of triples would need a placeholder time to start from.
EpiBranch._param_time_type(::StochasticTriple) = Float64

# A parameter that reaches a time would be compared in the race on its value
# alone, which reports a zero derivative without an error.
EpiBranch._time_value(x::StochasticTriple) = throw(
    ArgumentError(
        "decision_gradient differentiates probabilities only, but a parameter " *
            "reaches a time (a delay, a window or a duration). Keep it out of " *
            "`build`'s times until timed comparisons are supported."
    )
)

# The count-level path draws binomial counts from a separate stream the recorder
# does not see.
function _check_state(state)
    state isa EpiBranch.CountSimulationState && throw(
        ArgumentError(
            "decision_gradient needs the individual race, but this model runs " *
                "on the count-level path. Pass `stopping_rules`, such as " *
                "`[MaxTime(20.0)]`, to run individuals."
        )
    )
    return state
end

_value(x::StochasticTriple) = StochasticAD.value(x)
_value(x::Real) = x
_contribution(x::StochasticTriple) = StochasticAD.derivative_contribution(x)
_contribution(::Real) = 0.0

# One plain run before the first estimate, so that a model on the count-level
# path is refused before triples reach it.
function EpiBranch._decision_check(build, θ::AbstractVector{<:Real}, seed::Integer; kwargs...)
    _check_state(simulate(build(θ); rng = _Recorder(Xoshiro(seed)), kwargs...))
    return nothing
end

function EpiBranch._decision_run(
        build, θ::AbstractVector{<:Real}, outcome, seed::Integer; kwargs...
    )
    plain_model = build(θ)
    function run(ϑ)
        rec = _Recorder(Xoshiro(seed))
        spec = build(ϑ)
        EpiBranch._time_type(spec.process) <: StochasticTriple && throw(
            ArgumentError(
                "decision_gradient differentiates probabilities only, but a parameter " *
                    "reaches a transmission rate or kernel. Keep it out of the process " *
                    "in `build` until timed comparisons are supported."
            )
        )
        base = float(outcome(_check_state(simulate(spec; rng = rec, kwargs...))))
        isempty(rec.draws) && return base
        draws = identity.(rec.draws)
        indices = rec.indices
        original = StochasticAD.value.(draws)
        function replay(values)
            # Only the decision that differs is forced. The others are drawn
            # again from the same stream. They take their original value until
            # the run diverges and draws of their own after that.
            forced = Dict(i => v for (i, v, o) in zip(indices, values, original) if v != o)
            state = simulate(plain_model; rng = _Recorder(Xoshiro(seed), forced), kwargs...)
            return float(outcome(_check_state(state)))
        end
        return StochasticAD.propagate(replay, draws)
    end
    # StochasticAD draws the alternative values of its triples from one global
    # generator. Seed it for the run and put its state back afterwards.
    saved = copy(StochasticAD.RNG)
    Random.seed!(StochasticAD.RNG, seed)
    estimates = try
        StochasticAD.stochastic_triple(run, θ)
    finally
        copy!(StochasticAD.RNG, saved)
    end
    return _value(estimates[1]), map(_contribution, estimates)
end

end
