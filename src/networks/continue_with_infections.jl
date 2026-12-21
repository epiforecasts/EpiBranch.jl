# ── Continuing a network run with given infections by group ──────────
#
# At a pause every pending contact of a `NetworkProcess` is a listed pair: an
# infectious person, a neighbour not yet infected, the kernel's hazard from the
# time the infector's window opened, and the two people's infectiousness and
# susceptibility as a multiplier on it. A group's infections are drawn from
# those hazards one at a time in the order they fall. Each draw is the first
# of the group's remaining infections, placed on the step by the cumulative
# hazard of the group, and the earliest group goes next, so a person infected
# earlier in the step can infect later in it.
#
# Each infection is then settled by the ordinary race, resumed for just that
# pair: the route offers the one drawn contact, with its time as a point mass,
# and nothing else, so the race settles the case, its natural history and
# whatever the interventions do on infection, exactly as it would for a contact
# it had drawn itself. The state is left paused at the end of the step with a
# marker for its transmission, so the next `simulate(model, state; max_time)`
# redraws every pending contact from the kernel after that time.

# Takes the place of the process in `_continue_sellke!` so that the race is
# resumed over `route` in place of the network.
struct _ForcedStep{P, R}
    process::P
    route::R
end
struct _StepMarker end

struct _StuckStep <: Exception end
const _MAX_STEP_ATTEMPTS = 200

function continuation_transmission(f::_ForcedStep, state, continuation)
    return (;
        routes = ((continuation.rts[1][1], f.route),),
        watches = nothing, projections = nothing, transmission = _StepMarker(),
    )
end

# One contact still to come: the infector's window `[open, close)` on this pair,
# the kernel measured from `open`, the rate multiplier and the target's group.
struct _PendingPair{K, G}
    infector::Int
    target::Int
    kernel::K
    open::Float64
    close::Float64
    mult::Float64
    group::G
end

_pair_cumhazard(p::_PendingPair, s) =
    p.mult * -logccdf(p.kernel, clamp(s - p.open, 0.0, p.close - p.open))
_pair_hazard(p::_PendingPair, s) =
    p.open <= s < p.close ? p.mult * hazard(p.kernel, s - p.open) : 0.0

# The time from which a block on this pair never lifts, or `Inf`. Only a block
# that is certain, never released and declared standing, or already closed
# with the infector's window, can be left out of a hazard.
function _standing_block_from(sources, parent, contact, state)
    from = Inf
    for source in sources
        for risk in _iter_risks(competing_risk(source, parent, contact, state))
            risk.block_probability isa Real && risk.block_probability <= 0 && continue
            standing = risk.event_time isa Real && risk.block_probability isa Real &&
                risk.release_time isa Real && risk.block_probability >= 1 &&
                isinf(risk.release_time) &&
                (
                standing_block(source) ||
                    infectious_removal_time(source, parent) <= risk.event_time
            )
            standing || throw(
                ArgumentError(
                    "`$(nameof(typeof(source)))` blocks contacts in a way whose hazard " *
                        "cannot be listed: only a block that is certain and never lifts, " *
                        "declared with `standing_block` or as an infectious removal time, " *
                        "is supported"
                )
            )
            from = min(from, Float64(risk.event_time))
        end
    end
    return from
end

# Every pending pair at time `t` whose infector's window is still open or yet to
# open and whose target is not infected.
function _pending_pairs(process, state::SimulationState, w, from, ivs, sources, group, infectors, t)
    people = individuals(state)
    pairs = _PendingPair[]
    for i in infectors
        ind = people[i]
        open_t = Float64(window_open(ind, w))
        isfinite(open_t) || continue
        close_t = Float64(_route_close(ind, w, ivs))
        close_t > t || continue
        for (k, nb) in enumerate(_contacts(process.adjacency, i))
            nb == i && continue
            target = _realised!(state, nb)
            is_infected(target) && continue
            mult = Float64(ind.infectiousness * target.susceptibility)
            mult > 0 || continue
            kernel = _edge_kernel(process, i, k, nb, state, from)
            kernel isa ContinuousUnivariateDistribution || throw(
                ArgumentError(
                    "the contact interval must be continuous to continue with given " *
                        "infections, got $(typeof(kernel))"
                )
            )
            stop = min(close_t, _standing_block_from(sources, ind, target, state))
            stop > t || continue
            push!(pairs, _PendingPair(i, nb, kernel, open_t, stop, mult, group(target)))
        end
    end
    return pairs
end

# The hazard of the pairs of one group summed over `(t, s]`.
function _group_hazard(ps, t, s)
    total = 0.0
    for p in ps
        total += _pair_cumhazard(p, s) - _pair_cumhazard(p, t)
    end
    return total
end

# The time in `(t, t1]` at which the group's cumulative hazard reaches the
# fraction `v` of its total over the step.
function _invert_group_hazard(ps, t, t1, v)
    target = v * _group_hazard(ps, t, t1)
    lo, hi = t, t1
    for _ in 1:80
        mid = (lo + hi) / 2
        _group_hazard(ps, t, mid) < target ? (lo = mid) : (hi = mid)
    end
    return hi
end

function _forced_route(infector::Int, target::Int, time_from_open::Float64)
    return (inf, st) -> inf == infector ? ((target, Dirac(time_from_open)),) : ()
end
_no_route = (inf, st) -> ()

# Resume the paused race to `max_time`, with `route` as its only contacts.
function _step_race!(state::SimulationState, model, route, max_time)
    process = _process(model)
    return _continue_sellke!(
        state, state.rng, max_time, interventions(model), transmission_risks(process),
        recorder(model), _ForcedStep(process, route)
    )
end

_process(model::ModelSpec) = model.process
_process(model::TransmissionModel) = model

"""
    continue_with_infections!(model, state::SimulationState, infections;
                              max_time, group)

Continue a paused network run to `max_time` with `infections[g]` people infected
in each group `g` over the step, in place of the infections the race would draw.
`infections` maps each group to its count, and `group` is a function of an
[`Individual`](@ref) giving the group of the person at risk. A group left out has
none infected.

Each infection is drawn from the hazards of the contacts still pending, with its
own time, taking them in order of time: a person infected earlier in the step
can infect later in it, and the hazards are worked out again after each
infection. Who is infected does not depend on the level of transmission in a
group. A draw that uses up one group's infections before the person needed to
reach another has been infected is made again.

Returns a dictionary with the level of transmission each count implies: the
count over the hazard the group's contacts carried over the step, counted for
each person only until they were infected. It is the factor on the contact rate
for which the count is the expectation. A group with nothing at risk gives
`NaN`.

The model must be a [`NetworkProcess`](@ref) with a continuous contact interval
and no introductions. Its interventions must not propose actions, and any
contact they block must be blocked for good: through an infectious removal time
or a block declared with `EpiBranch.standing_block`. Any other model is refused,
as are infections where none are due, more infections than people at risk and
negative counts. After an error `state` is unchanged. The step leaves `state`
paused at `max_time`, so `simulate(model, state; max_time)` continues it.

```julia
model = ModelSpec(NetworkProcess(adjacency, Exponential(5.0));
    progression = [Transition(:recovered; from = :infection, delay = 6.0, terminal = true)])
state = simulate(model; n_initial = 3, max_time = 4.0)
levels = continue_with_infections!(model, state, Dict(:young => 5, :old => 2);
    max_time = 5.0, group = ind -> ind.id <= 50 ? :young : :old)
```
"""
function continue_with_infections!(
        model::Union{TransmissionModel, ModelSpec}, state::SimulationState,
        infections::AbstractDict{<:Any, <:Integer}; max_time::Real, group
    )
    process = _process(model)
    process isa NetworkProcess || throw(
        ArgumentError(
            "continue_with_infections! on a SimulationState is available for a " *
                "NetworkProcess, got $(typeof(process))"
        )
    )
    all(>=(0), values(infections)) || throw(ArgumentError("infections cannot be negative"))
    continuation = state.continuation
    (continuation === nothing || !continuation.cut_by_max_time) && throw(
        ArgumentError("state has no pending contacts to continue: it was not paused by `max_time`")
    )
    t0 = Float64(continuation.max_time)
    max_time > t0 || throw(
        ArgumentError("max_time ($max_time) must be past the state's own ($t0)")
    )
    (
        _timetype(state) === Float64 && continuation.introduction === nothing &&
            length(introductions(process)) == 0 && !_allows_reinfection(state)
    ) || throw(
        ArgumentError(
            "continue_with_infections! needs Float64 times, no introductions and no " *
                "reinfection"
        )
    )
    ivs = interventions(model)
    any(proposes_actions, ivs) && throw(
        ArgumentError(
            "an intervention that proposes actions acts during the step, so its " *
                "effect on the hazards cannot be listed"
        )
    )
    # The groups reach one another through the people infected in the step, and
    # a draw can use up one group's infections before the person needed to reach
    # another has been infected. Such a draw is started again.
    work, levels = nothing, nothing
    for _ in 1:_MAX_STEP_ATTEMPTS
        work = copy(state)
        work.rng = state.rng
        try
            levels = _continue_step!(
                model, process, work, infections, Float64(max_time), t0, group
            )
            break
        catch e
            e isa _StuckStep || rethrow()
            work = nothing
        end
    end
    work === nothing && throw(
        ArgumentError(
            "no draw of the given infections was found in $_MAX_STEP_ATTEMPTS " *
                "attempts: some group cannot be reached by `max_time` once the others " *
                "are infected"
        )
    )
    for name in fieldnames(SimulationState)
        setfield!(state, name, getfield(work, name))
    end
    model isa ModelSpec && _classify_cases!(state, model.case_definition, max_time)
    return levels
end

function _continue_step!(model, process, state::SimulationState, infections, t1, t0, group)
    w = state.continuation.rts[1][1]
    from = something(process.from, infectious_from(state.transitions))
    ivs = filter(iv -> risk_applies(iv, w), collect(interventions(model)))
    sources = (transmission_risks(process)..., ivs...)
    people = individuals(state)
    infectors = [i for i in eachindex(people) if is_infected(people[i])]
    remaining = Dict{Any, Int}(g => n for (g, n) in infections)
    hazard = Dict{Any, Float64}(g => 0.0 for g in keys(infections))
    # An event that never falls keeps the queue from emptying, which would end
    # the race as extinct and drop its continuation between two infections.
    queue = state.continuation.buffers.queue
    _enqueue!(queue, _Event(floatmax(Float64), 0, -1))
    t = t0
    while any(>(0), values(remaining))
        pairs = _pending_pairs(process, state, w, from, ivs, sources, group, infectors, t)
        by_group = Dict{Any, Vector{eltype(pairs)}}()
        for p in pairs
            push!(get!(by_group, p.group, eltype(pairs)[]), p)
        end
        tau, winner = Inf, nothing
        for (g, r) in remaining
            r > 0 || continue
            ps = get(by_group, g, nothing)
            # A group nothing yet reaches can be reached later in the step.
            ps === nothing && continue
            _group_hazard(ps, t, t1) > 0 || continue
            isfinite(_group_hazard(ps, t, t1)) || throw(
                ArgumentError("a contact is certain to occur within the step")
            )
            s = _invert_group_hazard(ps, t, t1, 1 - rand(state.rng)^(1 / r))
            s < tau && ((tau, winner) = (s, g))
        end
        if winner === nothing
            t == t0 && throw(
                ArgumentError(
                    "no contact is pending that could cause an infection in " *
                        join(repr.(collect(keys(filter(>(0) ∘ last, remaining)))), ", ")
                )
            )
            throw(_StuckStep())
        end
        tau = min(max(tau, nextfloat(t)), prevfloat(t1))
        for (g, ps) in by_group
            haskey(hazard, g) && (hazard[g] += _group_hazard(ps, t, tau))
        end
        ps = by_group[winner]
        weights = [_pair_hazard(p, tau) for p in ps]
        pick = ps[_pick(state.rng, weights)]
        event_time = pick.open + (tau - pick.open)
        _step_race!(
            state, model, _forced_route(pick.infector, pick.target, tau - pick.open),
            event_time
        )
        is_infected(individuals(state)[pick.target]) || throw(
            ArgumentError(
                "the contact drawn from person $(pick.infector) to $(pick.target) was " *
                    "blocked by a risk whose hazard cannot be listed"
            )
        )
        push!(infectors, pick.target)
        remaining[winner] -= 1
        t = event_time
    end
    pairs = _pending_pairs(process, state, w, from, ivs, sources, group, infectors, t)
    for g in keys(hazard)
        hazard[g] += _group_hazard(filter(p -> isequal(p.group, g), pairs), t, t1)
    end
    _step_race!(state, model, _no_route, t1)
    empty!(state.continuation.buffers.queue)
    return Dict(g => (hazard[g] > 0 ? n / hazard[g] : NaN) for (g, n) in infections)
end

function _pick(rng, weights)
    u = rand(rng) * sum(weights)
    c = 0.0
    for (i, w) in enumerate(weights)
        c += w
        u < c && return i
    end
    return something(findlast(>(0), weights), length(weights))
end
