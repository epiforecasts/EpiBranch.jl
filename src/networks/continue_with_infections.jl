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

function _cumhazard_sum(ps, s)
    total = 0.0
    for p in ps
        total += _pair_cumhazard(p, s)
    end
    return total
end

# The time in `(t, t1]` at which the hazard of the group reaches fraction `v` of its total,
# to within `1e-9 * (t1 - t)`.
function _invert_group_hazard(ps, t, t1, v)
    base = _cumhazard_sum(ps, t)
    total = _group_hazard(ps, t, t1)
    target = v * total
    lo, hi = t, t1
    f_lo, f_hi = -target, total - target
    tol = 1.0e-9 * (t1 - t)
    # False position with the Illinois correction.
    side = 0
    while hi - lo > tol && nextfloat(lo) < hi
        x = lo + (hi - lo) * (f_lo / (f_lo - f_hi))
        x = clamp(x, nextfloat(lo), prevfloat(hi))
        f = _cumhazard_sum(ps, x) - base - target
        if f < 0
            lo, f_lo = x, f
            side == -1 && (f_hi /= 2)
            side = -1
        else
            hi, f_hi = x, f
            side == 1 && (f_lo /= 2)
            side = 1
        end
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
        hazard[g] = get(hazard, g, 0.0) + _group_hazard(gp.pairs, gp.accounted, t)
        gp.accounted = t
    end
    return gp
end

function _push_pair(ps::AbstractVector, p)
    isempty(ps) && return [p]
    typeof(p) <: eltype(ps) && return push!(ps, p)
    return identity.(push!(append!(_PendingPair[], ps), p))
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

# The pending introduction of person `id`, from the hazard the paused run was given: the
# person's own law of the time of introduction, in force until `until`. The risks that
# act on an introduction are read with the person as their own infector, as the race does.
function _introduction_pair!(pairs, state::SimulationState, id, intro, sources, group, t)
    source, until = intro
    target = _realised!(state, id)
    is_infected(target) && return pairs
    mult = Float64(target.susceptibility)
    mult > 0 || return pairs
    law = community_introduction_law(source, id, target)
    law === nothing && return pairs
    stop = min(Float64(until), _standing_block_from(sources, target, target, state))
    stop > t || return pairs
    push!(pairs, _PendingPair(0, id, law, 0.0, stop, mult, group(target)))
    return pairs
end

# The pending introductions of every uninfected person, read once.
function _introduction_pairs(state::SimulationState, intro, sources, group, t)
    pairs = _PendingPair[]
    for id in eachindex(_people_to_read(state.individuals))
        _introduction_pair!(pairs, state, id, intro, sources, group, t)
    end
    return pairs
end

# Lists `extra` after `pairs`.
function _with_pairs(pairs, extra)
    isempty(extra) && return pairs
    return identity.(append!(append!(_PendingPair[], pairs), extra))
end

# Rebuild the introduction of each person changed by an action.
function _refresh_introductions!(store, hazard, state::SimulationState, changed, intro, sources, group, t)
    peek = _people_to_read(state.individuals)
    for c in changed
        1 <= c <= length(peek) || continue
        is_infected(peek[c]) && continue
        gp = get(store, group(_realised!(state, c)), nothing)
        if gp !== nothing && any(p -> p.infector == 0 && p.target == c, gp.pairs)
            _add_hazard_to!(hazard, group(_realised!(state, c)), gp, t)
            filter!(p -> !(p.infector == 0 && p.target == c), gp.pairs)
            gp.draw = NaN
        end
        fresh = _PendingPair[]
        _introduction_pair!(fresh, state, c, intro, sources, group, t)
        for p in fresh
            gp = get!(() -> _GroupPairs(typeof(p)[], t, NaN), store, p.group)
            _add_hazard_to!(hazard, p.group, gp, t)
            gp.pairs = _push_pair(gp.pairs, p)
            gp.draw = NaN
        end
    end
    return store
end

# The introductions of the paused run are drawn again from `t1`: the next introduction of
# each uninfected person, from their law given that none has happened by then.
function _redraw_introductions!(state::SimulationState, intro, t1, pos)
    source, until = intro
    c = state.continuation::_RaceContinuation
    b = c.buffers
    T = eltype(b.best)
    peek = _people_to_read(state.individuals)
    for id in eachindex(peek)
        is_infected(peek[id]) && continue
        target = _realised!(state, id)
        m = Float64(target.susceptibility)
        m > 0 || continue
        law = community_introduction_law(source, id, target)
        law === nothing && continue
        time = _time_at_log_survival(law, log(rand(state.rng)) / m + logccdf(law, t1))
        time < until || continue
        k = get(pos, id, 0)
        k == 0 && continue
        _propose!(b.queue, b.proposals, b.head, b.best, b.represents, k, 1, T(time), c.may_block)
    end
    return state
end

# Queue the introduction of person `id` at `time`, for the next race step to settle.
function _propose_introduction!(state::SimulationState, id, time, pos)
    c = state.continuation::_RaceContinuation
    b = c.buffers
    k = get(pos, id, 0)
    k == 0 && throw(ArgumentError("person $id is not part of the run"))
    _propose!(b.queue, b.proposals, b.head, b.best, b.represents, k, 1, eltype(b.best)(time), c.may_block)
    return state
end

# The paused run with its introductions replaced by `introduction`, and its proposals kept as lists.
function _with_introduction(c::_RaceContinuation, introduction)
    return _RaceContinuation(
        c.rts, c.members, c.contacts, introduction, c.watches, c.projections,
        c.max_generation, c.stopping_rules, c.capped_generation, c.max_time, c.buffers,
        true, c.cut_by_max_time, c.interventions, c.transmission, c.introduced
    )
end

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
later infection more likely), and it is closest for short steps. Returns a named
tuple `(; level, hazard, at_risk)` of dictionaries by group: `hazard` is the summed hazard
of the group's contacts over the step, `level` the count divided by it (`NaN`
if nothing was at risk), and `at_risk` the number of people with a contact at risk
in the step when it starts. All three have an entry for every group with a contact at
risk in the step, including one left out of `infections`.

The model must be a [`NetworkProcess`](@ref) with a continuous contact interval,
or one of mass-action mixing ([`HomogeneousProcess`](@ref),
[`MixingProcess`](@ref)), and have no [`IntroducedCases`](@ref). An
[`IntroductionHazard`](@ref) is allowed: each person not yet infected who has a rate
is at risk through it, as through a listed contact with an infector outside the
population, and it adds to the `hazard` and `at_risk` of their group. A person infected this
way is recorded with `:infection_route = :external`. A given infection cannot be one,
because it names an infector. The rates are read once for each person in each call, and the
introductions the run had drawn beyond `max_time` are drawn again from the end of the
step, given that none has happened. On a network, interventions
may propose actions, such as contact tracing and ring vaccination; those due up
to each drawn infection are applied before the hazards are listed again, the rest
at `max_time`. A mass-action model with an intervention that reads contacts, as
these two do, is refused with an `ArgumentError`. A draw fails if an action has
protected its person. The next draw starts from the time of the failed one. The
level is approximate because it counts the hazard of contacts with that person
up to the failed draw. Any contact an intervention blocks must be blocked for good, through an infectious removal time or
`EpiBranch.standing_block`. Other models, infections where none are due, more
infections than people at risk and negative counts throw an error, leaving
`state` unchanged. Afterwards `state` is paused at `max_time`.

```julia
model = ModelSpec(NetworkProcess(adjacency, Exponential(5.0));
    progression = [Transition(:recovered; from = :infection, delay = 6.0, terminal = true)])
state = simulate(model; n_initial = 3, max_time = 4.0)
(; level, hazard) = continue_with_infections!(model, state, Dict(:young => 5, :old => 2);
    max_time = 5.0, group = ind -> ind.id <= 50 ? :young : :old)
```

    continue_with_infections!(model, state::SimulationState, infections::AbstractVector;
                              max_time, group = Returns(:all))

Continue with the infections themselves, given as named tuples `(id, time, infector)`.
They are applied in order of time, with the interventions due in between, and the same
named tuple `(; level, hazard, at_risk)` is returned, with the hazard of a group that has
none of the given infections as well. An impossible infection (time outside the step, person
already infected or protected, infector not infected, not infectious or without contact)
throws an `ArgumentError` and leaves `state` unchanged.

```julia
given = [(id = 12, time = 4.3, infector = 11), (id = 13, time = 4.7, infector = 12)]
(; level, hazard) = continue_with_infections!(model, state, given; max_time = 5.0)
```
"""
function continue_with_infections!(
        model::Union{TransmissionModel, ModelSpec}, state::SimulationState,
        infections::AbstractDict{<:Any, <:Integer}; max_time::Real, group
    )
    all(>=(0), values(infections)) || throw(ArgumentError("infections cannot be negative"))
    return _continue_with!(model, state, infections, max_time, group)
end

function continue_with_infections!(
        model::Union{TransmissionModel, ModelSpec}, state::SimulationState,
        infections::AbstractVector{<:NamedTuple{(:id, :time, :infector)}};
        max_time::Real, group = Returns(:all)
    )
    return _continue_with!(model, state, infections, max_time, group)
end

# Under mass action a case's contacts are drawn and traced for its whole infectious window
# when it settles, past the pause. A step replaces those contacts with its own infections,
# which would leave traces of contacts that never happen.
_refuse_contact_readers(route, ivs) = nothing
_refuse_contact_readers(::_RecordedContacts, ivs) = _throw_contact_readers()
_refuse_contact_readers(::MassAction, ivs) =
    any(_reads_contacts, ivs) ? _throw_contact_readers() : nothing
_throw_contact_readers() = throw(
    ArgumentError(
        "continue_with_infections! cannot continue a mass-action model with an " *
            "intervention that reads contacts, such as contact tracing or ring " *
            "vaccination, in the model or in the run so far. Use a NetworkProcess. A run " *
            "started with the intervention can also be continued, without given " *
            "infections, with `simulate(model, state; max_time)`"
    )
)

function _continue_with!(model, state::SimulationState, infections, max_time, group)
    process = _process(model)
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
    _refuse_contact_readers(continuation.rts[1][2], interventions(model))
    t0 = Float64(continuation.max_time)
    max_time > t0 || throw(
        ArgumentError("max_time ($max_time) must be past the state's own ($t0)")
    )
    (
        _timetype(state) === Float64 && continuation.introduced === nothing &&
            !_allows_reinfection(state)
    ) || throw(
        ArgumentError(
            "continue_with_infections! needs Float64 times, no `IntroducedCases` and no " *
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

# Rebuild the pairs of the infected people among `changed` and their contacts.
function _refresh_pairs!(
        store, hazard, process, state::SimulationState, changed, w, from, ivs, sources,
        group, t
    )
    peek = _people_to_read(state.individuals)
    affected = Set{Int}()
    for c in changed
        1 <= c <= length(peek) || continue
        is_infected(peek[c]) && push!(affected, c)
        for nb in _contacts(process.adjacency, c)
            is_infected(peek[nb]) && push!(affected, nb)
        end
    end
    isempty(affected) && return store
    for (g, gp) in store
        any(p -> p.infector in affected, gp.pairs) || continue
        _add_hazard_to!(hazard, g, gp, t)
        filter!(p -> p.infector ∉ affected, gp.pairs)
        gp.draw = NaN
    end
    fresh = _PendingPair[]
    for i in affected
        _infector_pairs!(fresh, process, state, i, w, from, ivs, sources, group, t)
    end
    for p in fresh
        gp = get!(() -> _GroupPairs(typeof(p)[], t, NaN), store, p.group)
        _add_hazard_to!(hazard, p.group, gp, t)
        gp.pairs = _push_pair(gp.pairs, p)
        gp.draw = NaN
    end
    return store
end

_can_contact(process::NetworkProcess, route, from, to) =
    to in _contacts(process.adjacency, from)
_can_contact(process::NetworkProcess, route::MassAction, from, to) =
    _can_contact_mass_action(route, from, to)
_can_contact(process, route::MassAction, from, to) =
    _can_contact_mass_action(route, from, to)
_can_contact_mass_action(route, from, to) =
    haskey(route.group_of, from) && haskey(route.group_of, to) &&
    route.rate[route.group_of[from], route.group_of[to]] > 0

# Check one given infection; return its infector, target, time and window opening.
function _check_given(inf, process, route, state, w, ivs, t, t1)
    people = _people_to_read(state.individuals)
    (1 <= inf.id <= length(people) && 1 <= inf.infector <= length(people)) ||
        throw(ArgumentError("infection of person $(inf.id) by $(inf.infector) names an unknown person"))
    time = Float64(inf.time)
    (t < time <= t1) || throw(
        ArgumentError(
            "the infection of person $(inf.id) at time $time is outside the step " *
                "($t, $t1]"
        )
    )
    is_infected(people[inf.id]) && throw(
        ArgumentError("person $(inf.id) is already infected at time $time")
    )
    is_infected(people[inf.infector]) || throw(
        ArgumentError("infector $(inf.infector) of person $(inf.id) is not infected")
    )
    _can_contact(process, route, inf.infector, inf.id) || throw(
        ArgumentError("person $(inf.infector) has no contact with person $(inf.id)")
    )
    ind = people[inf.infector]
    open_t = Float64(window_open(ind, w))
    (open_t <= time < Float64(_route_close(ind, w, ivs))) || throw(
        ArgumentError(
            "infector $(inf.infector) is not infectious at time $time, when it infects " *
                "person $(inf.id)"
        )
    )
    return inf.infector, inf.id, min(max(time, nextfloat(t)), prevfloat(t1)), open_t
end

# An upper bound on the number of uninfected people outside `at_risk` exposed by infections in the step.
function _people_exposed_later(process::NetworkProcess, route, peek, at_risk)
    seen = copy(at_risk)
    frontier = collect(at_risk)
    while !isempty(frontier)
        v = pop!(frontier)
        for u in _contacts(process.adjacency, v)
            (u in seen || is_infected(peek[u])) && continue
            push!(seen, u)
            push!(frontier, u)
        end
    end
    return length(seen) - length(at_risk)
end

function _people_exposed_later(process, route, peek, at_risk)
    reached = Set(route.group_of[v] for v in at_risk)
    frontier = collect(reached)
    while !isempty(frontier)
        a = pop!(frontier)
        for b in eachindex(route.groups)
            (b in reached || route.rate[a, b] <= 0) && continue
            push!(reached, b)
            push!(frontier, b)
        end
    end
    total = sum(count(id -> !is_infected(peek[id]), route.groups[b]) for b in reached; init = 0)
    return max(total - length(at_risk), 0)
end

function _continue_step!(
        model, process::FixedPopulationProcess, state::SimulationState, infections, t1,
        t0, group
    )
    original = state.continuation::_RaceContinuation
    w, route = original.rts[1]
    from = resolved_from(process, state.transitions)
    ivs = filter(iv -> risk_applies(iv, w), collect(interventions(model)))
    sources = (transmission_risks(process)..., ivs...)
    people = _people_to_read(state.individuals)
    marker = original.transmission
    infectors = marker isa _StepMarker && marker.infectors !== nothing ?
        copy(marker.infectors) : [i for i in eachindex(people) if is_infected(people[i])]
    given = infections isa AbstractVector
    order = given ? sortperm([Float64(i.time) for i in infections]) : Int[]
    # Check every id before reading any, to avoid indexing out of bounds.
    if given
        for i in infections
            (
                i.id isa Integer && i.infector isa Integer &&
                    1 <= i.id <= length(people) && 1 <= i.infector <= length(people)
            ) ||
                throw(
                ArgumentError(
                    "infection of person $(i.id) by $(i.infector) names an unknown person"
                )
            )
        end
    end
    # The introductions of the paused run are listed here as pending infections and drawn
    # again after the step, so the race has none of its own to settle in between.
    intro = original.introduction
    pos = _member_positions(original.members)
    intro_sources = (
        transmission_risks(process)...,
        filter(iv -> risk_applies(iv, nothing), collect(interventions(model)))...,
    )
    if intro !== nothing
        b = original.buffers
        _reset_proposals!(
            b.queue, b.proposals, b.head, b.best, b.represents, b.processed, b.openings,
            original.may_block; introductions = false
        )
        state.continuation = _with_introduction(original, (nothing, intro[2]))
    end
    counts = Dict{Any, Int}()
    for i in infections
        g = given ? group(_realised!(state, i.id)) : first(i)
        counts[g] = given ? get(counts, g, 0) + 1 : last(i)
    end
    remaining = given ? Dict{Any, Int}() : copy(counts)
    hazard = Dict{Any, Float64}(g => 0.0 for g in keys(counts))
    # Keeps the queue from emptying, which would end the race as extinct.
    queue = state.continuation.buffers.queue
    _enqueue!(queue, _Event(floatmax(Float64), 0, -1))
    acting = any(proposes_actions, ivs)
    incremental = route isa Function
    changed = Set{Int}()
    t = t0
    rebuild = true
    introductions = intro === nothing ? _PendingPair[] :
        _introduction_pairs(state, intro, intro_sources, group, t)
    store = _group_store(
        _with_pairs(
            _pending_pairs(process, route, state, w, from, ivs, sources, group, infectors, t),
            introductions
        ), t
    )
    at_risk = Dict{Any, Set{Int}}()
    for gp in values(store), p in gp.pairs
        _pair_cumhazard(p, t1) > _pair_cumhazard(p, t0) || continue
        ids = p.target isa _TargetSet ? p.target.ids : (p.target,)
        union!(get!(() -> Set{Int}(), at_risk, p.group), ids)
    end
    if !given
        short = [g for (g, r) in counts if r > length(get(at_risk, g, Set{Int}()))]
        if !isempty(short)
            all_ids = union!(Set{Int}(), values(at_risk)...)
            extra = _people_exposed_later(process, route, people, all_ids)
            for g in short
                available = length(get(at_risk, g, Set{Int}())) + extra
                counts[g] > available && throw(
                    ArgumentError(
                        "$(counts[g]) infections were asked in group $(repr(g)), but at most " *
                            "$available people there can be reached in the step"
                    )
                )
            end
        end
    end
    acting && incremental && (state.scratch[_CHANGED_KEY] = changed)
    next = 1
    while given ? next <= length(order) : any(>(0), values(remaining))
        if given
            inf = infections[order[next]]
            next += 1
            infector, target, tau, open_t = _check_given(inf, process, route, state, w, ivs, t, t1)
            winner = group(_realised!(state, target))
            gp = get(store, winner, nothing)
            gp === nothing || (gp.draw = NaN)
        else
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
            infector, open_t = pick.infector, pick.open
        end
        event_time = open_t + (tau - open_t)
        infector == 0 && _propose_introduction!(state, target, event_time, pos)
        # The last event and the end of the step are adjacent floats.
        event_time > t || throw(_StuckStep())
        _step_race!(
            state, model,
            infector == 0 ? ((inf, st) -> ()) : _forced_route(infector, target, tau - open_t),
            event_time; reconcile = false, rebuild
        )
        # Rebuild again when actions are queued, because they can pass the next contact.
        rebuild = acting
        t = event_time
        _compact_openings!(state.continuation.buffers.openings, t)
        if !is_infected(individuals(state)[target])
            # A listed contact fails only if an action has protected the target since the
            # hazards were listed. A block that cannot be listed is refused at listing.
            given && throw(
                ArgumentError(
                    "person $target cannot be infected by $infector at time $(infections[order[next - 1]].time)"
                )
            )
            acting || throw(
                ArgumentError(
                    "the contact drawn from person $infector to $target was " *
                        "blocked by a risk whose hazard cannot be listed"
                )
            )
        else
            push!(infectors, target)
            given || (remaining[winner] -= 1)
            haskey(store, winner) && (store[winner].draw = NaN)
        end
        if incremental
            is_infected(individuals(state)[target]) && _update_pairs!(
                store, hazard, process, state, target, w, from, ivs, sources, group, t
            )
            if acting
                _refresh_pairs!(
                    store, hazard, process, state, changed, w, from, ivs, sources, group, t
                )
                intro === nothing || _refresh_introductions!(
                    store, hazard, state, changed, intro, intro_sources, group, t
                )
                empty!(changed)
            end
        else
            for (g, gp) in store
                _add_hazard_to!(hazard, g, gp, t)
            end
            introductions = intro === nothing ? _PendingPair[] :
                _introduction_pairs(state, intro, intro_sources, group, t)
            store = _group_store(
                _with_pairs(
                    _pending_pairs(
                        process, route, state, w, from, ivs, sources, group, infectors, t
                    ), introductions
                ), t
            )
        end
    end
    delete!(state.scratch, _CHANGED_KEY)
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
        original.rts, c.members, c.contacts, intro,
        original.watches, original.projections, c.max_generation, c.stopping_rules,
        c.capped_generation, c.max_time, c.buffers, c.may_block, c.cut_by_max_time,
        c.interventions, _StepMarker(unwrapped, infectors), c.introduced
    )
    intro === nothing || _redraw_introductions!(state, intro, t1, pos)
    # A group left out of the counts whose pending contacts all open after the
    # step was never at risk in it.
    filter!(((g, h),) -> h > 0 || haskey(counts, g), hazard)
    level = Dict{Any, Float64}(
        g => (h > 0 ? get(counts, g, 0) / h : NaN) for (g, h) in hazard
    )
    at_risk = Dict{Any, Int}(g => length(get(at_risk, g, ())) for g in keys(hazard))
    return (; level, hazard, at_risk)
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
