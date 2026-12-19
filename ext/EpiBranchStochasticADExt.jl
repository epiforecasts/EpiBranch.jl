module EpiBranchStochasticADExt

# `decision_gradient` differentiates through the probability of each discrete
# decision of the race. A run is a pure function of its seed, the parameters and
# the value of each decision, so the alternative of a decision is a rerun from
# the seed with that decision forced, and `propagate` supplies the weights and
# the choice of which alternative to evaluate.

using EpiBranch: EpiBranch, simulate
using Distributions: Distributions, Bernoulli, Dirac, Distribution, cdf, quantile, invlogccdf, logccdf, logpdf, params, partype
using Random: Random, AbstractRNG
using StochasticAD: StochasticAD, StochasticTriple

# The start of a case's isolation, known only to lie in `[lower, upper)`.
mutable struct _LazyDelay
    iso::EpiBranch.Isolation
    law::Distribution
    reference::Float64
    lower::Float64
    upper::Float64
end

Base.copy(d::_LazyDelay) = _LazyDelay(d.iso, d.law, d.reference, d.lower, d.upper)

# Wraps the generator of a run and counts its decisions. With triples it keeps
# the draw of each decision whose probability carries a derivative, and in a
# replay it overrides the decisions in `forced`.
mutable struct _Recorder{R <: AbstractRNG, T} <: AbstractRNG
    rng::R
    count::Int
    forced::Dict{Int, Int}
    indices::Vector{Int}
    draws::Vector{T}
    timed::Bool
    split::Bool
    score::Float64
    pathwise::Bool
    delays::Dict{Int, _LazyDelay}
end

_Recorder(rng::AbstractRNG, forced = Dict{Int, Int}(); split = false, pathwise = false) =
    _Recorder(rng, 0, forced, Int[], Any[], false, split, 0.0, pathwise, Dict{Int, _LazyDelay}())

Random.rng_native_52(r::_Recorder) = Random.rng_native_52(r.rng)
Random.rand(r::_Recorder, sp::Random.SamplerType{UInt64}) = rand(r.rng, sp)
Base.copy(r::_Recorder) =
    _Recorder(
    copy(r.rng), r.count, copy(r.forced), copy(r.indices), copy(r.draws), r.timed, r.split, r.score,
    r.pathwise, Dict(k => copy(v) for (k, v) in r.delays)
)

# A keyed stream taken from `CommonRandomNumbers`. The recorder it came from
# counts its decisions.
struct _Keyed{R <: _Recorder, S <: AbstractRNG} <: AbstractRNG
    rec::R
    rng::S
end

Random.rng_native_52(k::_Keyed) = Random.rng_native_52(k.rng)
Random.rand(k::_Keyed, sp::Random.SamplerType{UInt64}) = rand(k.rng, sp)

const _Source = Union{_Recorder, _Keyed}
_core(r::_Recorder) = r
_core(k::_Keyed) = k.rec
_source(r::_Recorder) = r.rng
_source(k::_Keyed) = k.rng

EpiBranch.stream(rec::_Recorder, id, purpose) = _keyed(rec, rec.rng, id, purpose)
_keyed(rec, ::AbstractRNG, id, purpose) = rec
_keyed(rec, c::EpiBranch.CommonRandomNumbers, id, purpose) =
    _Keyed(rec, EpiBranch.stream(c, id, purpose))
EpiBranch.register_lineage!(rec::_Recorder, id, parent_id, place) =
    EpiBranch.register_lineage!(rec.rng, id, parent_id, place)

# The uniform is consumed whether or not the decision is forced. A replay
# therefore stays on the stream of the original run.
function EpiBranch._draw_decision(r::_Source, p::StochasticTriple)
    rec = _core(r)
    rec.count += 1
    draw = rand(_source(r), Bernoulli(p))
    push!(rec.indices, rec.count)
    push!(rec.draws, draw)
    return StochasticAD.value(draw) == 1
end

function EpiBranch._draw_decision(r::_Source, p::Real)
    rec = _core(r)
    rec.count += 1
    hit = rand(_source(r), Bernoulli(p)) == 1
    forced = get(rec.forced, rec.count, nothing)
    return forced === nothing ? hit : forced == 1
end

# Whether a vaccine takes in a person is also a decision of the run. The
# recorder keeps the draw as a decision, so a parameter of the take is
# differentiated through it. A plain run through the generator gets a draw
# that it multiplies by.
EpiBranch._take_draw(rec::_Source, p) = EpiBranch._draw_decision(rec, p)

# Every draw against a probability, whichever intervention or attribute makes
# it, is a decision of the run.
EpiBranch._draw_below(rec::_Source, p) = EpiBranch._draw_decision(rec, p)

# A triple enters probabilities only. The number type of the state stays
# Float64 because a state of triples would need a placeholder time to start from.
EpiBranch._param_time_type(::StochasticTriple) = Float64

EpiBranch._time_of_type(::Type{<:StochasticTriple}) = Float64

# Whether the contact falls inside `[open_t, close_t]` is a Bernoulli decision;
# its time given the decision is a plain number from the same uniform.
function EpiBranch._contact_time(
        rec::_Recorder, max_time, pair_rng, kernel, m, open_t, close_t, infector_id
    )
    delay = get(rec.delays, infector_id, nothing)
    if delay !== nothing
        partype(kernel) <: StochasticTriple && throw(
            ArgumentError(
                "decision_gradient cannot differentiate a kernel parameter together " *
                    "with the law of an isolation delay."
            )
        )
        return _before_isolation!(
            rec, delay, open_t + EpiBranch._traits_scaled_draw(pair_rng, kernel, m), close_t
        )
    end
    # A replay runs on plain numbers. It must follow the decisions of the run
    # it replays, so it splits the draw whenever that run did.
    if partype(kernel) <: StochasticTriple
        isfinite(max_time) && throw(
            ArgumentError(
                "decision_gradient cannot differentiate a kernel parameter with a " *
                    "time horizon (`max_time` or `MaxTime`): a contact is compared " *
                    "with the horizon."
            )
        )
        rec.timed = true
        rec.split = true
    end
    rec.split || return open_t + EpiBranch._traits_scaled_draw(pair_rng, kernel, m)
    m <= 0 && return oftype(open_t, Inf)
    window = close_t - open_t
    ℓ = isfinite(window) ? m * logccdf(kernel, window) : -Inf
    inside = isfinite(window) ? EpiBranch._draw_decision(pair_rng, -expm1(ℓ)) : true
    v = rand(pair_rng)
    inside || return oftype(open_t, Inf)
    lp = log1p(v * expm1(ℓ)) / m
    t = lp isa StochasticTriple ? StochasticAD.value(invlogccdf(kernel, lp)) :
        EpiBranch._time_at_log_survival(kernel, lp)
    return open_t + t
end

function _before_isolation!(rec, delay, t, close_t)
    (t > close_t || t <= delay.lower) && return t
    t >= delay.upper && return oftype(t, Inf)
    logsurvival(x) = logccdf(delay.law, x - delay.reference)
    ref = delay.lower > delay.reference ? logsurvival(delay.lower) : 0.0
    after = exp(logsurvival(t) - ref)
    beyond = isfinite(delay.upper) ? exp(logsurvival(delay.upper) - ref) : 0.0
    started_after = EpiBranch._draw_decision(rec, (after - beyond) / (1 - beyond))
    started_after ? (delay.lower = t) : (delay.upper = t)
    return started_after ? t : oftype(t, Inf)
end

function EpiBranch._isolation_delay(iso, r::_Source, individual, reference)
    rec = _core(r)
    x = iso.delay
    (rec.pathwise && x isa Distribution && !(x isa Dirac) && isfinite(reference)) ||
        return EpiBranch._sample_time(x, r, individual)
    rec.delays[individual.id] = _LazyDelay(iso, x, reference, reference, Inf)
    return Inf
end

# The start of an isolation is never drawn in the race. Once the run is over it
# is drawn from the delay law given the interval the contacts left, as a plain
# number, so that an outcome reading the isolation sees a value from the right
# law. It carries no derivative.
function _record_isolations!(state, rec::_Recorder)
    people = EpiBranch.individuals(state)
    for (id, d) in rec.delays
        lo = d.lower > d.reference ? cdf(d.law, d.lower - d.reference) : 0.0
        hi = isfinite(d.upper) ? cdf(d.law, d.upper - d.reference) : 1.0
        u = lo + rand(rec.rng) * (hi - lo)
        t = d.reference + quantile(d.law, u)
        isfinite(t) || continue
        ind = people[findfirst(p -> p.id == id, people)]
        EpiBranch._isolate!(d.iso, ind, state, t, Inf)
    end
    return state
end

function EpiBranch._proposal_time(rec::_Recorder, best, t)
    rec.timed && isfinite(best) && throw(
        ArgumentError(
            "decision_gradient cannot differentiate a kernel parameter when two " *
                "proposals compete to infect the same person (a network with a cycle). The " *
                "gradient would miss the derivative of the earlier proposal, which is the " *
                "threshold of the comparison."
        )
    )
    return EpiBranch._time_value(t)
end

function EpiBranch._constant_threshold(rec::_Recorder, t, constant)
    rec.timed && t != constant && throw(
        ArgumentError(
            "decision_gradient cannot differentiate a kernel parameter under a risk " *
                "that starts or ends at a time, such as isolation or quarantine: the " *
                "risk is compared with a contact time. The gradient would miss the " *
                "derivative of the time at which the risk starts or ends, which is the " *
                "threshold of the comparison."
        )
    )
    return nothing
end

EpiBranch._time_at_log_survival(kernel, ::StochasticTriple) = throw(
    ArgumentError(
        "decision_gradient cannot differentiate a kernel parameter when a contact is " *
            "drawn again, which happens after a blocked contact (a leaky vaccine or " *
            "isolation) or when a record the contact depends on changes."
    )
)

_orders_events(iv) = iv isa EpiBranch.ContactTracing || iv isa EpiBranch.RingVaccination ||
    iv isa EpiBranch._CapacityWrapper
function _orders_events(iv::EpiBranch.InterventionWrapper)
    return iv isa EpiBranch._CapacityWrapper || _orders_events(EpiBranch.wrapped_intervention(iv))
end

# Whether an intervention compares the transmission time of a contact with a
# calendar threshold. The default is the cautious answer from
# `gates_on_population_clock`. It is true for a wrapper that depends on the
# clock and for a type that does not say otherwise. A vaccination compares the
# time only if its dose is not in force from time zero or its protection wanes
# or ends. Isolation and quarantine are caught where their risk is compared
# with a time.
_gates_on_time(iv) = EpiBranch.gates_on_population_clock(iv)
function _gates_on_time(iv::EpiBranch.InterventionWrapper)
    return EpiBranch.gates_on_population_clock(iv) || _gates_on_time(EpiBranch.wrapped_intervention(iv))
end
function _gates_on_time(iv::EpiBranch.MassVaccination)
    e_t = iv.eligibility_time
    d = EpiBranch.delay_to_immunity(iv)
    ready = e_t isa Real && d isa Real && e_t + d <= 0
    return !(
        ready && EpiBranch.leaky_waning(iv) === nothing &&
            EpiBranch._never_ends(EpiBranch.all_or_nothing_duration(iv))
    )
end
_gates_on_time(::EpiBranch.AbstractVaccination) = true
_gates_on_time(::EpiBranch.Isolation) = false

_isolation_only(iv) = iv isa EpiBranch.Isolation &&
    iv.post_isolation_transmission isa Real && iszero(iv.post_isolation_transmission) &&
    iv.duration isa Real && isinf(iv.duration) &&
    !(iv.test_sensitivity isa EpiBranch.AtTestTime)

_delay_differentiated(iv) = iv.delay isa Distribution && partype(iv.delay) <: StochasticTriple

function _check_untimed(model)
    any(_orders_events, model.interventions) && throw(
        ArgumentError(
            "decision_gradient cannot differentiate a kernel parameter with contact " *
                "tracing, ring vaccination or a capacity limit: the order in which " *
                "contacts are handled changes the run."
        )
    )
    any(_gates_on_time, model.interventions) && throw(
        ArgumentError(
            "decision_gradient cannot differentiate a kernel parameter with an " *
                "intervention that compares a contact time with a threshold, such as " *
                "a `Scheduled` window, a vaccine with an `eligibility_time` after the " *
                "start, a `delay_to_immunity`, waning or an end to protection."
        )
    )
    return nothing
end

# A parameter in a transmission rate or kernel gets a derivative only through
# the pair kernel of a network process. Other processes compare values
# directly and give a zero or biased derivative.
function _check_process(process)
    process isa EpiBranch.NetworkProcess && return nothing
    _has_triple(process) || return nothing
    throw(
        ArgumentError(
            "decision_gradient differentiates a parameter in a transmission rate " *
                "or kernel only for the pair kernel of a `NetworkProcess`. " *
                "Keep it out of the process in `build`."
        )
    )
end

_has_triple(::StochasticTriple) = true
_has_triple(::Union{Real, Symbol, AbstractString, Function, Nothing}) = false
_has_triple(x::Distribution) = _has_triple(params(x))
_has_triple(x::Union{Tuple, AbstractArray}) = any(_has_triple, x)
function _has_triple(x)
    return isstructtype(typeof(x)) &&
        any(i -> _has_triple(getfield(x, i)), 1:fieldcount(typeof(x)))
end

# The run reads the value of the draw and keeps the derivative of its
# log-density in `rec.score`.
function EpiBranch._sample_time(x, r::_Source, args...)
    rec = _core(r)
    d = EpiBranch.resolve(x, args...)
    t = rand(r, d)
    if d isa Distribution && !(d isa Dirac) && !(t isa StochasticTriple)
        hasmethod(params, Tuple{typeof(d)}) &&
            any(p -> p isa StochasticTriple, params(d)) && throw(
            ArgumentError(
                "decision_gradient cannot differentiate a parameter of $(typeof(d)): " *
                    "its draw does not carry the derivative. Use a law drawn as a " *
                    "transform of a uniform or exponential, such as `Exponential`."
            )
        )
    end
    t isa StochasticTriple || return float(t)
    (d isa Distribution && !(d isa Dirac)) || return EpiBranch._time_value(float(t))
    lp = logpdf(d, StochasticAD.value(t))
    lp isa StochasticTriple && (rec.score += lp.δ)
    return float(StochasticAD.value(t))
end

EpiBranch._time_value(x::StochasticTriple) = throw(
    ArgumentError(
        "decision_gradient differentiates the parameters of a distribution of " *
            "times and probabilities, but a parameter is a fixed time (a delay, " *
            "a window or a duration). Give the time a distribution."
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
    _check_state(simulate(build(θ); rng = _Recorder(EpiBranch.CommonRandomNumbers(seed)), kwargs...))
    return nothing
end

function EpiBranch._decision_run(
        build, θ::AbstractVector{<:Real}, outcome, seed::Integer; kwargs...
    )
    plain_model = build(θ)
    pathwise_shape = plain_model.process isa EpiBranch.NetworkProcess &&
        length(plain_model.interventions) == 1 && _isolation_only(only(plain_model.interventions))
    scores = Float64[]
    function run(ϑ)
        spec = build(ϑ)
        # The delay is kept as a law only where it carries a derivative; a
        # constant delay keeps the plain draw, so that a kernel parameter is
        # not refused.
        pathwise = pathwise_shape && _delay_differentiated(only(spec.interventions))
        rec = _Recorder(EpiBranch.CommonRandomNumbers(seed); pathwise)
        _check_process(spec.process)
        state = _check_state(simulate(spec; rng = rec, kwargs...))
        base = float(outcome(_record_isolations!(state, rec)))
        rec.timed && _check_untimed(plain_model)
        split = rec.split
        push!(scores, rec.score)
        isempty(rec.draws) && return base
        draws = identity.(rec.draws)
        indices = rec.indices
        original = StochasticAD.value.(draws)
        function replay(values)
            # Only the decision that differs is forced. The others are drawn
            # again from the same stream. They take their original value until
            # the run diverges and draws of their own after that.
            forced = Dict(i => v for (i, v, o) in zip(indices, values, original) if v != o)
            rep = _Recorder(EpiBranch.CommonRandomNumbers(seed), forced; split, pathwise)
            state = _check_state(simulate(plain_model; rng = rep, kwargs...))
            return float(outcome(_record_isolations!(state, rep)))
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
    value = _value(estimates[1])
    return value, [_contribution(e) + value * s for (e, s) in zip(estimates, scores)]
end

end
