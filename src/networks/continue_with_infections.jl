# ── Continuing a network run with given infections by group ──────────

# Stands in for the process in `_continue_sellke!` so the race resumes over `route`.
struct _ForcedStep{P, R}
    process::P
    route::R
end
# `infectors` lists the infected people whose window may still be open. The next step reads
# it instead of scanning everyone realised.
struct _StepMarker{T}
    transmission::T
    infectors::Union{Nothing, Vector{Int}}
end
_StepMarker(transmission) = _StepMarker(transmission, nothing)

struct _StuckStep <: Exception end
const _MAX_STEP_ATTEMPTS = 200

function continuation_transmission(f::_ForcedStep, state, continuation)
    return (;
        routes = ((continuation.rts[1][1], f.route),),
        watches = nothing, projections = nothing, transmission = _StepMarker(nothing),
    )
end

# A pending contact: window `[open, close)`, kernel measured from `open`.
struct _PendingPair{T, K, G}
    infector::Int
    target::T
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

# The time from which a block on this pair never lifts, or `Inf`.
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

# Targets that share a kernel and a group, drawn in proportion to `weights`.
struct _TargetSet
    ids::Vector{Int}
    weights::Vector{Float64}
end
_pick_target(rng, target::Int) = target
_pick_target(rng, targets::_TargetSet) = targets.ids[_pick(rng, targets.weights)]

# Drop infectors whose window has closed by `t`.
function _drop_closed!(infectors, state, w, ivs, t)
    people = _people_to_read(state.individuals)
    return filter!(i -> Float64(_route_close(people[i], w, ivs)) > t, infectors)
end

# The pairs of infector `i` at time `t`: uninfected targets and a window not yet closed.
function _infector_pairs!(
        pairs, process::NetworkProcess, state::SimulationState, i, w, from, ivs, sources,
        group, t
    )
    ind = individuals(state)[i]
    peek = _people_to_read(state.individuals)
    open_t = Float64(window_open(ind, w))
    isfinite(open_t) || return pairs
    close_t = Float64(_route_close(ind, w, ivs))
    close_t > t || return pairs
    for (k, nb) in enumerate(_contacts(process.adjacency, i))
        nb == i && continue
        is_infected(peek[nb]) && continue
        target = _realised!(state, nb)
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
        stop > max(t, open_t) || continue
        push!(pairs, _PendingPair(i, nb, kernel, open_t, stop, mult, group(target)))
    end
    return pairs
end

# Every pair at time `t` with an uninfected target and an infector window not yet closed.
function _pending_pairs(
        process::NetworkProcess, route::Function, state::SimulationState, w, from, ivs, sources,
        group, infectors, t
    )
    _drop_closed!(infectors, state, w, ivs, t)
    pairs = _PendingPair[]
    for i in infectors
        _infector_pairs!(pairs, process, state, i, w, from, ivs, sources, group, t)
    end
    return identity.(pairs)
end

# Hazard of a group's pairs over `(t, s]`.
function _group_hazard(ps, t, s)
    total = 0.0
    for p in ps
        total += _pair_cumhazard(p, s) - _pair_cumhazard(p, t)
    end
    return total
end

# The time in `(t, t1]` at which the hazard of the group reaches fraction `v` of its total,
# to within `1e-9 * (t1 - t)`.
function _invert_group_hazard(ps, t, t1, v)
    base = sum(p -> _pair_cumhazard(p, t), ps)
    target = v * _group_hazard(ps, t, t1)
    lo, hi = t, t1
    tol = 1.0e-9 * (t1 - t)
    while hi - lo > tol && nextfloat(lo) < hi
        mid = (lo + hi) / 2
        (sum(p -> _pair_cumhazard(p, mid), ps) - base) < target ? (lo = mid) : (hi = mid)
    end
    return hi
end

# The pending pairs of a group, the time up to which their hazard is in the step total, and the
# drawn time of its next infection (`NaN` when it needs a new draw).
mutable struct _GroupPairs
    pairs::AbstractVector
    accounted::Float64
    draw::Float64
end

function _group_store(pairs, t)
    by_group = Dict{Any, Vector{eltype(pairs)}}()
    for p in pairs
        push!(get!(by_group, p.group, eltype(pairs)[]), p)
    end
    return Dict{Any, _GroupPairs}(g => _GroupPairs(identity.(ps), t, NaN) for (g, ps) in by_group)
end

function _add_hazard_to!(hazard, g, gp::_GroupPairs, t)
    if t > gp.accounted
        haskey(hazard, g) && (hazard[g] += _group_hazard(gp.pairs, gp.accounted, t))
        gp.accounted = t
    end
    return gp
end

function _push_pair(ps::AbstractVector, p)
    isempty(ps) && return [p]
    typeof(p) <: eltype(ps) && return push!(ps, p)
    return identity.(_PendingPair[ps..., p])
end

# The same under mass action, with pairs sharing a kernel, group and block time listed together.
function _pending_pairs(
        process, route::MassAction, state::SimulationState, w, from, ivs, sources,
        group, infectors, t
    )
    _drop_closed!(infectors, state, w, ivs, t)
    people = individuals(state)
    peek = _people_to_read(state.individuals)
    pairs = _PendingPair[]
    for i in infectors
        ind = people[i]
        open_t = Float64(window_open(ind, w))
        isfinite(open_t) || continue
        close_t = Float64(_route_close(ind, w, ivs))
        close_t > t || continue
        a = route.group_of[i]
        for (b, members) in enumerate(route.groups)
            r = route.rate[a, b]
            r > 0 || continue
            kernel = Exponential(inv(r))
            route.calendar === nothing ||
                (kernel = _CalendarScaledKernel(kernel, route.calendar, open_t))
            cells = Dict{Tuple{Any, Float64}, _TargetSet}()
            for id in members
                is_infected(peek[id]) && continue
                target = _realised!(state, id)
                sus = Float64(target.susceptibility)
                sus > 0 || continue
                stop = min(close_t, _standing_block_from(sources, ind, target, state))
                stop > max(t, open_t) || continue
                cell = get!(() -> _TargetSet(Int[], Float64[]), cells, (group(target), stop))
                push!(cell.ids, id)
                push!(cell.weights, sus)
            end
            for ((g, stop), cell) in cells
                mult = Float64(ind.infectiousness) * sum(cell.weights)
                push!(pairs, _PendingPair(i, cell, kernel, open_t, stop, mult, g))
            end
        end
    end
    return identity.(pairs)
end

_pending_pairs(process, route::_RecordedContacts, args...) =
    _pending_pairs(process, route.route, args...)

function _forced_route(infector::Int, target::Int, time_from_open::Float64)
    return (inf, st) -> inf == infector ? ((target, Dirac(time_from_open)),) : ()
end

# Resume the paused race to `max_time`, with `route` as its only contacts.
# `reconcile = false` skips the full pass over every realised person and `rebuild = false`
# the rebuild of the proposals.
function _step_race!(
        state::SimulationState, model, route, max_time; reconcile = true, rebuild = true
    )
    process = _process(model)
    generation = state.current_generation
    _continue_sellke!(
        state, state.rng, max_time, interventions(model), transmission_risks(process),
        recorder(model), _ForcedStep(process, route); reconcile, rebuild
    )
    reconcile || (state.current_generation = max(generation, state.current_generation))
    return state
end

_process(model::ModelSpec) = model.process
_process(model::TransmissionModel) = model

"""
    continue_with_infections!(model, state::SimulationState, infections;
                              max_time, group)

Continue a paused network run to `max_time` with `infections[g]` people infected
in each group `g` over the step. `group` maps an [`Individual`](@ref) at risk to
its group; a group left out has none infected.

Infections are drawn in order of time from the hazards of the pending contacts,
which are recomputed after each one. Each time is placed as if the hazards
stayed at their values after the previous infection. The draw is therefore an
approximation to the natural process conditioned on the counts when the hazards
rise a lot within the step (a person infected early adds contacts that make a
later infection more likely), and it is closest for short steps. Returns a
dictionary with, for each group, the count divided by the summed hazard of its
contacts over the step (`NaN` if nothing was at risk).

The model must be a [`NetworkProcess`](@ref) with a continuous contact interval,
or one of mass-action mixing ([`HomogeneousProcess`](@ref),
[`MixingProcess`](@ref)), and have no introductions. Interventions may propose
actions, such as contact tracing and ring vaccination; those due up to each
drawn infection are applied before the hazards are listed again, the rest at
`max_time`. A draw fails if an action has protected its person. The next draw
starts from the time of the failed one. The level is approximate because it
counts the hazard of contacts with that person up to the failed draw. Any
contact an intervention blocks must be blocked for good, through an infectious removal time or
`EpiBranch.standing_block`. Other models, infections where none are due, more
infections than people at risk and negative counts throw an error, leaving
`state` unchanged. Afterwards `state` is paused at `max_time`.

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
    all(>=(0), values(infections)) || throw(ArgumentError("infections cannot be negative"))
    continuation = state.continuation
    (continuation === nothing || !continuation.cut_by_max_time) && throw(
        ArgumentError("state has no pending contacts to continue: it was not paused by `max_time`")
    )
    (process isa NetworkProcess || resumable_route(continuation.rts[1][2])) || throw(
        ArgumentError(
            "continue_with_infections! on a SimulationState is available for a " *
                "NetworkProcess or a model of mass-action mixing, got $(typeof(process))"
        )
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

# Remove the pairs to the person just infected and add the pairs of the new infector.
function _update_pairs!(
        store, hazard, process, state::SimulationState, target, w, from, ivs, sources,
        group, t
    )
    g_target = group(individuals(state)[target])
    gp = get(store, g_target, nothing)
    if gp !== nothing
        _add_hazard_to!(hazard, g_target, gp, t)
        filter!(p -> p.target != target && p.close > t, gp.pairs)
        gp.draw = NaN
    end
    fresh = _PendingPair[]
    _infector_pairs!(fresh, process, state, target, w, from, ivs, sources, group, t)
    for p in fresh
        gp = get!(() -> _GroupPairs(typeof(p)[], t, NaN), store, p.group)
        _add_hazard_to!(hazard, p.group, gp, t)
        gp.pairs = _push_pair(gp.pairs, p)
        gp.draw = NaN
    end
    return store
end

function _continue_step!(model, process, state::SimulationState, infections, t1, t0, group)
    original = state.continuation::_RaceContinuation
    w, route = original.rts[1]
    from = something(process.from, infectious_from(state.transitions))
    ivs = filter(iv -> risk_applies(iv, w), collect(interventions(model)))
    sources = (transmission_risks(process)..., ivs...)
    people = _people_to_read(state.individuals)
    marker = original.transmission
    infectors = marker isa _StepMarker && marker.infectors !== nothing ?
        copy(marker.infectors) : [i for i in eachindex(people) if is_infected(people[i])]
    remaining = Dict{Any, Int}(g => n for (g, n) in infections)
    hazard = Dict{Any, Float64}(g => 0.0 for g in keys(infections))
    # Keeps the queue from emptying, which would end the race as extinct.
    queue = state.continuation.buffers.queue
    _enqueue!(queue, _Event(floatmax(Float64), 0, -1))
    acting = any(proposes_actions, ivs)
    incremental = route isa Function && !acting
    t = t0
    rebuild = true
    store = _group_store(
        _pending_pairs(process, route, state, w, from, ivs, sources, group, infectors, t), t
    )
    while any(>(0), values(remaining))
        tau, winner = Inf, nothing
        for (g, r) in remaining
            r > 0 || continue
            gp = get(store, g, nothing)
            gp === nothing && continue
            if isnan(gp.draw) || gp.draw <= t
                total = _group_hazard(gp.pairs, t, t1)
                if total > 0
                    isfinite(total) || throw(
                        ArgumentError("a contact is certain to occur within the step")
                    )
                    gp.draw = _invert_group_hazard(gp.pairs, t, t1, 1 - rand(state.rng)^(1 / r))
                else
                    gp.draw = Inf
                end
            end
            gp.draw < tau && ((tau, winner) = (gp.draw, g))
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
        ps = store[winner].pairs
        weights = [_pair_hazard(p, tau) for p in ps]
        pick = ps[_pick(state.rng, weights)]
        target = _pick_target(state.rng, pick.target)
        event_time = pick.open + (tau - pick.open)
        # The last event and the end of the step are adjacent floats.
        event_time > t || throw(_StuckStep())
        _step_race!(
            state, model, _forced_route(pick.infector, target, tau - pick.open),
            event_time; reconcile = false, rebuild
        )
        rebuild = false
        t = event_time
        if !is_infected(individuals(state)[target])
            # A listed contact fails only if an action has protected the target since the
            # hazards were listed. A block that cannot be listed is refused at listing.
            acting || throw(
                ArgumentError(
                    "the contact drawn from person $(pick.infector) to $target was " *
                        "blocked by a risk whose hazard cannot be listed"
                )
            )
        else
            # Tracing and ring vaccination read the contacts a route recorded.
            route isa _RecordedContacts && push!(
                get!(route.kept, individuals(state)[target].parent_id, valtype(route.kept)()),
                (target, convert(fieldtype(eltype(valtype(route.kept)), 2), event_time))
            )
            push!(infectors, target)
            remaining[winner] -= 1
            store[winner].draw = NaN
        end
        if incremental
            _update_pairs!(
                store, hazard, process, state, target, w, from, ivs, sources, group, t
            )
        else
            for (g, gp) in store
                _add_hazard_to!(hazard, g, gp, t)
            end
            store = _group_store(
                _pending_pairs(process, route, state, w, from, ivs, sources, group, infectors, t), t
            )
        end
    end
    for (g, gp) in store
        _add_hazard_to!(hazard, g, gp, t1)
    end
    _drop_closed!(infectors, state, w, ivs, t)
    _step_race!(state, model, (inf, st) -> (), t1; rebuild)
    empty!(state.continuation.buffers.queue)
    c = state.continuation::_RaceContinuation
    _compact_openings!(c.buffers.openings, t1)
    unwrapped = marker isa _StepMarker ? marker.transmission : marker
    state.continuation = _RaceContinuation(
        map(fieldnames(_RaceContinuation)) do name
            name in (:rts, :watches, :projections) ? getfield(original, name) :
                name === :transmission ? _StepMarker(unwrapped, infectors) : getfield(c, name)
        end...
    )
    return Dict(g => (hazard[g] > 0 ? n / hazard[g] : NaN) for (g, n) in infections)
end

# Keep one opening, the earliest, per open infector and route.
function _compact_openings!(openings, t1)
    special = findfirst(o -> o.infector != 0, openings)
    keep = special === nothing ? length(openings) : special - 1
    first_of = Dict{Tuple{Int, Int}, Int}()
    for idx in (keep + 1):length(openings)
        o = openings[idx]
        o.close_t > t1 || continue
        key = (o.infector, o.route)
        j = get(first_of, key, 0)
        if j == 0
            first_of[key] = idx
        elseif o.open_t < openings[j].open_t
            openings[j] = _RouteOpening(o.infector, o.route, o.open_t, openings[j].close_t)
        end
    end
    kept = sort!(collect(values(first_of)))
    for (n, idx) in enumerate(kept)
        openings[keep + n] = openings[idx]
    end
    resize!(openings, keep + length(kept))
    return openings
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
