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

# A draw that cannot be finished. `refusal` is the error to raise if no other draw can be.
struct _StuckStep <: Exception
    refusal::ArgumentError
end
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
            _stands(source, risk, parent) || throw(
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

# What can protect a person from a contact for good.
_protection(sources) = filter(has_competing_risk, sources)

# The time from which no contact of case `from` can infect person `id`, or `Inf`. Protection
# that is partial or can lift does not count.
function _protected_from(protection, from, id, state)
    isempty(protection) && return Inf
    people = individuals(state)
    parent, contact = people[from], people[id]
    time = Inf
    for source in protection
        for risk in _iter_risks(competing_risk(source, parent, contact, state))
            _stands(source, risk, parent) && (time = min(time, Float64(risk.event_time)))
        end
    end
    return time
end

# Whether a block is certain and never lifts.
_stands(source, risk, parent) =
    risk.event_time isa Real && risk.block_probability isa Real &&
    risk.release_time isa Real && risk.block_probability >= 1 &&
    isinf(risk.release_time) &&
    (standing_block(source) || infectious_removal_time(source, parent) <= risk.event_time)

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
        hazard[g] = get(hazard, g, 0.0) + _group_hazard(gp.pairs, gp.accounted, t)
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
later infection more likely), and it is closest for short steps. Returns a named
tuple `(; level, hazard, at_risk)` of dictionaries by group: `hazard` is the summed hazard
of the group's contacts over the step, `level` the count divided by it (`NaN`
if nothing was at risk), and `at_risk` the number of people with a contact at risk
in the step when it starts. All three have an entry for every group with a contact at
risk in the step, including one left out of `infections`.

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
On a mass-action model they cannot be given this way with an intervention other than
[`ContactTracing`](@ref) that acts on contacts, such as [`RingVaccination`](@ref), or with
a trace action written outside the package, in `model` or in one the run used before.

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
    work, levels, refusal = nothing, nothing, nothing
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
            work, refusal = nothing, e.refusal
        end
    end
    work === nothing && throw(refusal)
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

_can_contact(process::NetworkProcess, route, from, to) =
    to in _contacts(process.adjacency, from)
_can_contact(process::NetworkProcess, route::MassAction, from, to) =
    _can_contact_mass_action(route, from, to)
_can_contact(process, route::MassAction, from, to) =
    _can_contact_mass_action(route, from, to)
_can_contact(process::NetworkProcess, route::_RecordedContacts, from, to) =
    _can_contact_mass_action(route.route, from, to)
_can_contact(process, route::_RecordedContacts, from, to) =
    _can_contact_mass_action(route.route, from, to)
_can_contact_mass_action(route, from, to) =
    haskey(route.group_of, from) && haskey(route.group_of, to) &&
    route.rate[route.group_of[from], route.group_of[to]] > 0

# The people each group has at risk between `t0` and `t1`.
function _people_at_risk(store, t0, t1)
    at_risk = Dict{Any, Set{Int}}()
    for gp in values(store), p in gp.pairs
        _pair_cumhazard(p, t1) > _pair_cumhazard(p, t0) || continue
        ids = p.target isa _TargetSet ? p.target.ids : (p.target,)
        union!(get!(() -> Set{Int}(), at_risk, p.group), ids)
    end
    return at_risk
end

_no_draw_found() = ArgumentError(
    "no draw of the given infections was found in $_MAX_STEP_ATTEMPTS " *
        "attempts: some group cannot be reached by `max_time` once the others " *
        "are infected"
)

# Check what can be checked of the given infections before the step: the time and the
# person of each, and the infector where they are infected already.
function _check_given_first(
        infections, order, process, route, state, w, ivs, protection, t, t1
    )
    isempty(order) && return nothing
    people = _people_to_read(state.individuals)
    foreach(k -> _check_time_and_person(infections[k], people, t, t1), order)
    for (n, k) in enumerate(order)
        inf = infections[k]
        (n == 1 || is_infected(people[inf.infector])) || continue
        _check_given(inf, process, route, state, w, t, t1)
        refusal = _infectious_refusal(inf, state, w, ivs)
        refusal === nothing || throw(refusal)
        _protected_from(protection, inf.infector, inf.id, state) <= inf.time &&
            throw(_protected_refusal(inf))
    end
    return nothing
end

function _check_time_and_person(inf, people, t, t1)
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
    return time
end

_protected_refusal(inf) = ArgumentError(
    "person $(inf.id) cannot be infected by $(inf.infector) at time $(inf.time)"
)

# Whether the infector of a given infection would be infectious at its time if no
# intervention had acted on them.
function _infectious_untraced(inf, state, w)
    ind = _people_to_read(state.individuals)[inf.infector]
    return Float64(window_open(ind, w)) <= inf.time < Float64(_route_close(ind, w, ()))
end

# The error for a given infection whose infector is not infectious at its time, or `nothing`.
function _infectious_refusal(inf, state, w, ivs)
    ind = _people_to_read(state.individuals)[inf.infector]
    time = Float64(inf.time)
    Float64(window_open(ind, w)) <= time < Float64(_route_close(ind, w, ivs)) && return nothing
    return ArgumentError(
        "infector $(inf.infector) is not infectious at time $time, when it infects " *
            "person $(inf.id)"
    )
end

# Check the rest of one given infection; return its infector, target, time and window opening.
function _check_given(inf, process, route, state, w, t, t1)
    people = _people_to_read(state.individuals)
    (1 <= inf.id <= length(people) && 1 <= inf.infector <= length(people)) ||
        throw(ArgumentError("infection of person $(inf.id) by $(inf.infector) names an unknown person"))
    time = _check_time_and_person(inf, people, t, t1)
    is_infected(people[inf.infector]) || throw(
        ArgumentError("infector $(inf.infector) of person $(inf.id) is not infected")
    )
    _can_contact(process, route, inf.infector, inf.id) || throw(
        ArgumentError("person $(inf.infector) has no contact with person $(inf.id)")
    )
    open_t = Float64(window_open(people[inf.infector], w))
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
    route = route isa _RecordedContacts ? route.route : route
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

# The step places its own infections, so contacts drawn for after the pause with people a
# contact can still infect do not stand: `_meet_target!` draws those with a person it
# infects. Drop them, and withdraw the traces they left. Contacts with people infected or
# protected by the pause cannot transmit, and stand. Only cases have contacts, so no other trace rests on one that is
# withdrawn.
_discard_contacts_after!(route, state, ivs, protection, t0, after_step) = nothing
function _discard_contacts_after!(
        route::_RecordedContacts, state, ivs, protection, t0, after_step
    )
    people = _people_to_read(state.individuals)
    cannot_infect(from, id) =
        is_infected(people[id]) || _protected_from(protection, from, id, state) <= t0
    for (from, contacts) in route.kept
        filter!(c -> c[2] <= t0 || cannot_infect(from, c[1]), contacts)
    end
    log = _start_trace_log!(state)
    if !after_step || isnan(log.paused_at)
        log.paused_at = t0
        empty!(log.protections)
    end
    protection in log.protections || push!(log.protections, protection)
    _note_tracers!(state, ivs)
    withdrawn = Int[]
    for (id, attempts) in log.records
        is_infected(people[id]) && continue
        _traces_must_stay(attempts) && continue
        stands(r) = r.not_before <= t0 || cannot_infect(r.from, id)
        all(stands, attempts) && continue
        gone = filter(!stands, attempts)
        filter!(stands, attempts)
        foreach(r -> _forget_offer!(state, r, id), gone)
        any(r -> r.hit, gone) || continue
        _drop_lapsed!(attempts)
        push!(withdrawn, id)
    end
    sort!(withdrawn)
    # What stands goes back for everyone before anyone asks for capacity again.
    foreach(id -> _reinstate_traces!(state, individuals(state)[id], log.records[id]), withdrawn)
    foreach(id -> _ask_again!(state, individuals(state)[id], log.records[id]), withdrawn)
    _offer_passed_over!(route, state, ivs, log, t0)
    return nothing
end

# Contacts are drawn again when a run continues after a step. The model can have changed, and
# contacts that could not transmit in the step can do so now.
_discard_redrawn!(route, w, state, interventions, risks, t0, after_step) = nothing
function _discard_redrawn!(
        route::_RecordedContacts, w, state, interventions, risks, t0, after_step
    )
    log = _trace_log(state)
    (log === nothing || isnan(log.paused_at)) && return nothing
    sources = (risks..., filter(iv -> risk_applies(iv, w), collect(interventions))...)
    return _discard_contacts_after!(
        route, state, interventions, _protection(sources), t0, after_step
    )
end

# A step names its infections and draws no other contact that could infect. Contacts with
# people who are infected or protected cannot transmit, but tracing follows them. These
# functions draw those of the step and trace them. A pair has one contact, so one on record is not drawn again, nor is
# one that the draw before the step had settled.

# Until when each case meets people. `close` has the end its infectious window had when it
# settled: a quarantine that ends the window later leaves the contacts after it, unless it
# is one of those in `preventing`, which stop the meeting itself. `drawn_whole` has the
# cases whose contacts were all drawn before the first step, and `t0` is the start of the
# step.
struct _ContactWindows{W, I, P}
    w::W
    ivs::I
    preventing::P
    close::Dict{Int, Float64}
    drawn_whole::Set{Int}
    t0::Float64
end

function _ContactWindows(route, state, w, ivs, t0)
    openings = state.continuation.buffers.openings
    windows = _ContactWindows(
        w, ivs, filter(prevents_contact, ivs), Dict{Int, Float64}(),
        _drawn_whole(route, openings, state), Float64(t0)
    )
    foreach(o -> _note_window!(route, windows, o), openings)
    return windows
end

_note_window!(route, windows, opening) = nothing
function _note_window!(::_RecordedContacts, windows, opening)
    opening.infector > 0 && opening.close_t > windows.t0 &&
        (windows.close[opening.infector] = Float64(opening.close_t))
    return nothing
end

function _contact_close(windows, case)
    (; w, ivs, preventing, close) = windows
    settled = get(() -> Float64(_route_close(case, w, ivs)), close, case.id)
    return min(settled, Float64(_route_close(case, w, preventing)))
end

# The cases that can meet people in the step: those in `infectors`, and those whose
# quarantine leaves them contacts that cannot infect.
_contact_cases(windows, infectors) =
    vcat(infectors, sort!(setdiff(collect(keys(windows.close)), infectors)))

# A window without an end was only drawn up to the pause, even if a quarantine has ended it
# since, and the contacts of a case infected in a step are drawn step by step.
_drawn_whole(route, openings, state) = Set{Int}()
function _drawn_whole(::_RecordedContacts, openings, state)
    people = _people_to_read(state.individuals)
    paused_at = _trace_log(state).paused_at
    return Set{Int}(
        o.infector for o in openings
            if o.infector > 0 && isfinite(o.close_t) &&
            people[o.infector].infection_time <= paused_at
    )
end

# Whether all contacts of case `id` with `target` were drawn before the first step and
# stand, because none of them could infect.
function _all_on_record(windows, id, target, state)
    id in windows.drawn_whole || return false
    log = _trace_log(state)
    return log !== nothing && _protected_throughout(log, id, target, state)
end

# The contacts of case `id` between `t` and `t1` with everyone infected by now. Returns
# whether there are any.
_meet_infected!(route, state, ivs, positions, windows, id, t, t1) = false
function _meet_infected!(
        route::_RecordedContacts, state, ivs, positions, windows, id, t, t1
    )
    people = individuals(state)
    case = people[id]
    from, to = max(window_open(case, windows.w), t), min(_contact_close(windows, case), t1)
    from < to || return false
    met = copy(_propose_own(route.route, id, state, from, to, false, true, true; in_step = true))
    filter!(c -> c[1] != id && is_infected(people[c[1]]), met)
    if id in windows.drawn_whole
        _drop_known_contacts!(met, route, id, state)
    else
        known = get(route.kept, id, ())
        filter!(c -> !any(k -> k[1] == c[1], known), met)
    end
    _record_contacts!(route, state, ivs, positions, id, met)
    return !isempty(met)
end

# The contacts of the other cases with `target`, whom `infector` infects at `t`, from then
# to `t1`. A case that could no longer infect `target` before `t` can have met them since.
# Returns the time from which it drew the contact of each case.
_meet_target!(
    route, state, ivs, positions, windows, protection, cases, infector, target, t, t1
) = nothing
function _meet_target!(
        route::_RecordedContacts, state, ivs, positions, windows, protection, cases,
        infector, target, t, t1
    )
    m = route.route
    b = m.group_of[target]
    drawn_from = Dict{Int, Float64}()
    for id in cases
        (id == infector || id == target) && continue
        case = individuals(state)[id]
        since = max(min(_protected_from(protection, id, target, state), t), windows.t0)
        from = max(window_open(case, windows.w), since)
        to = min(_contact_close(windows, case), t1)
        from < to || continue
        drawn_from[id] = from
        any(c -> c[1] == target, get(route.kept, id, ())) && continue
        _all_on_record(windows, id, target, state) && continue
        r = m.rate[m.group_of[id], b] * case.infectiousness
        bound = r * m.max_susceptibility[b]
        bound > 0 || continue
        met = valtype(route.kept)()
        _sample_contacts!(
            met, state, (target,), r, bound, true, from, to - from, m.calendar,
            stream(state.rng, (id, target), :step_contact); in_step = true
        )
        _record_contacts!(route, state, ivs, positions, id, met)
    end
    return drawn_from
end

# The contacts of case `id` between `t` and `t1` with uninfected people, from the time no
# contact of the pair can infect. `failed` has the people whose draw failed, with the times
# from which `_meet_target!` drew their contacts.
function _meet_protected!(
        route::_RecordedContacts, state, ivs, positions, windows, protection, failed, id, t, t1
    )
    people = individuals(state)
    case = people[id]
    from, to = max(window_open(case, windows.w), t), min(_contact_close(windows, case), t1)
    from < to || return nothing
    m = route.route
    known = get(route.kept, id, ())
    met = valtype(route.kept)()
    for c in copy(_propose_own(m, id, state, from, to, false, true, true; in_step = true))
        target = c[1]
        (target == id || is_infected(people[target])) && continue
        any(k -> k[1] == target, known) && continue
        since = _protected_from(protection, id, target, state)
        stop = haskey(failed, target) ? min(to, get(failed[target], id, Inf)) : to
        since < stop || continue
        _all_on_record(windows, id, target, state) && continue
        if c[2] >= since
            c[2] < stop && push!(met, c)
            continue
        end
        # No contact happened before `since`, which could have infected. Draw the
        # first one after it.
        r = m.rate[m.group_of[id], m.group_of[target]] * case.infectiousness
        _sample_contacts!(
            met, state, (target,), r, r * m.max_susceptibility[m.group_of[target]], true,
            since, stop - since, m.calendar, stream(state.rng, (id, target), :step_contact);
            in_step = true
        )
    end
    _record_contacts!(route, state, ivs, positions, id, met)
    return nothing
end

function _record_contacts!(route, state, ivs, positions, id, met)
    isempty(met) && return nothing
    append!(get!(route.kept, id, valtype(route.kept)()), met)
    _trace_contacts_of!(state, ivs, positions, route, id, met)
    return nothing
end

# A ring offers each contact to tracing once, from the first member that has them, and
# passes over the rest. Where the contact with that member is discarded, offer the next
# member's. Its trace arrives after the pause.
function _offer_passed_over!(route, state, ivs, log, t0)
    isempty(log.ring_sources) && return nothing
    people = individuals(state)
    tracers = filter(_traces_forward, ivs)
    log.earliest = nextfloat(Float64(t0))
    try
        for (root, id) in sort!(collect(keys(log.ring_sources)))
            is_infected(people[id]) && continue
            sources = log.ring_sources[(root, id)]
            before = first(sources)
            met = nothing
            while !isempty(sources)
                contacts = get(route.kept, first(sources), ())
                i = findfirst(c -> c[1] == id, contacts)
                i === nothing || (met = contacts[i][2]; break)
                popfirst!(sources)
            end
            met === nothing && (delete!(log.ring_sources, (root, id)); continue)
            first(sources) == before && continue
            _offer_from_ring!(state, tracers, log, root, first(sources), id, met)
        end
    finally
        log.earliest = -Inf
    end
    return nothing
end

function _offer_from_ring!(state, tracers, log, root, from, id, met)
    ind, member = individuals(state)[id], individuals(state)[from]
    standing = get(log.records, id, _TraceRecord[])
    # A schedule that refuses the new offer would withdraw these with it.
    _traces_must_stay(standing) && return nothing
    log.records[id] = _TraceRecord[]
    log.withdrawn = false
    # The marks `_walk_ring!` sets on a member it passes through.
    member.state[:_ring_hop] = true
    member.state[:_walk_origin] = root
    for iv in tracers
        trace_contacts!(iv, state, member, [ind], [met])
    end
    delete!(member.state, :_ring_hop)
    delete!(member.state, :_walk_origin)
    prepend!(log.records[id], standing)
    if any(r -> r.hit, standing) && log.withdrawn
        # A schedule that refused a new trace withdrew the others with it. A later
        # tracer may have traced the person again since.
        _reinstate_traces!(state, ind, log.records[id])
        _ask_again!(state, ind, log.records[id])
    end
    return nothing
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
    all_ivs = Tuple(interventions(model))
    positions = _member_positions(original.members)
    marker = original.transmission
    after_step = marker isa _StepMarker && marker.infectors !== nothing
    infectors = after_step ?
        copy(marker.infectors) : [i for i in eachindex(people) if is_infected(people[i])]
    given = infections isa AbstractVector
    order = given ? sortperm([Float64(i.time) for i in infections]) : Int[]
    # A step withdraws the traces of the contacts it discards, and nothing else that
    # those contacts led to. A given infection could then keep a dose or a trace of one.
    # The model can have changed at an earlier pause.
    log = _trace_log(state)
    given && !isempty(infections) && route isa _RecordedContacts &&
        (any(_acts_for_good, all_ivs) || (log !== nothing && log.lasting)) && throw(
        ArgumentError(
            "infections cannot be given as `(id, time, infector)` on a mass-action model " *
                "with an intervention other than `ContactTracing` that acts on contacts, " *
                "such as `RingVaccination`, or a trace action written outside the " *
                "package, now or earlier in the run: what it did for contacts drawn " *
                "after the pause would stay"
        )
    )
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
    protection = _protection(sources)
    _discard_contacts_after!(route, state, all_ivs, protection, t0, after_step)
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
    incremental = route isa Function && !acting
    t = t0
    rebuild = true
    # Infections that cannot happen are refused before anything is drawn.
    given && _check_given_first(
        infections, order, process, route, state, w, ivs, protection, t0, t1
    )
    store = _group_store(
        _pending_pairs(process, route, state, w, from, ivs, sources, group, infectors, t0), t0
    )
    at_risk = _people_at_risk(store, t0, t1)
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
    # When protection known before the step starts, for the people given. It is read against a
    # case, and holds for another infector whose contact gives the same time.
    known = Dict{Int, Float64}()
    if given && !isempty(order)
        case = infections[first(order)].infector
        for i in infections
            known[i.id] = _protected_from(protection, case, i.id, state)
        end
    end
    met = false
    failed = Dict{Int, Dict{Int, Float64}}()
    drawn_from = nothing
    windows = _ContactWindows(route, state, w, all_ivs, t0)
    cases = _contact_cases(windows, infectors)
    for id in cases
        met |= _meet_infected!(
            route, state, all_ivs, positions, windows, id, t0, t1
        )
    end
    if met
        # A trace of one of these contacts can end the window of a case.
        store = _group_store(
            _pending_pairs(process, route, state, w, from, ivs, sources, group, infectors, t0), t0
        )
        at_risk = _people_at_risk(store, t0, t1)
    end
    next = 1
    while given ? next <= length(order) : any(>(0), values(remaining))
        if given
            inf = infections[order[next]]
            next += 1
            infector, target, tau, open_t = _check_given(inf, process, route, state, w, t, t1)
            late = _infectious_refusal(inf, state, w, ivs)
            # A contact this step has drawn can have ended the window through a trace, and the
            # infector's own isolation can have been drawn in it.
            late === nothing || throw(
                route isa _RecordedContacts && _infectious_untraced(inf, state, w) ?
                    _StuckStep(late) : late
            )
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
                throw(_StuckStep(_no_draw_found()))
            end
            tau = min(max(tau, nextfloat(t)), prevfloat(t1))
            ps = store[winner].pairs
            weights = [_pair_hazard(p, tau) for p in ps]
            pick = ps[_pick(state.rng, weights)]
            target = _pick_target(state.rng, pick.target)
            infector, open_t = pick.infector, pick.open
        end
        event_time = open_t + (tau - open_t)
        # The last event and the end of the step are adjacent floats.
        event_time > t || throw(_StuckStep(_no_draw_found()))
        # As in an uninterrupted race, the contact is recorded and traced before the
        # case it infects settles. The window of that case then ends at its quarantine.
        if route isa _RecordedContacts
            contact = (target, convert(fieldtype(eltype(valtype(route.kept)), 2), event_time))
            push!(get!(route.kept, infector, valtype(route.kept)()), contact)
            _trace_contacts_of!(state, all_ivs, positions, route, infector, (contact,))
            drawn_from = _meet_target!(
                route, state, all_ivs, positions, windows, protection, cases, infector,
                target, event_time, t1
            )
        end
        _step_race!(
            state, model, _forced_route(infector, target, tau - open_t),
            event_time; reconcile = false, rebuild
        )
        # Rebuild again when actions are queued, because they can pass the next contact.
        rebuild = acting
        t = event_time
        if !is_infected(individuals(state)[target])
            # A listed contact fails only if an action has protected the target since the
            # hazards were listed. A block that cannot be listed is refused at listing.
            if given
                refusal = _protected_refusal(infections[order[next - 1]])
                # Another draw can help only if this step led to the protection.
                since = _protected_from(protection, infector, target, state)
                redraw = route isa _RecordedContacts && since > t0 && since != known[target]
                throw(redraw ? _StuckStep(refusal) : refusal)
            end
            acting || throw(
                ArgumentError(
                    "the contact drawn from person $infector to $target was " *
                        "blocked by a risk whose hazard cannot be listed"
                )
            )
            drawn_from === nothing || get!(failed, target, drawn_from)
        else
            push!(infectors, target)
            push!(cases, target)
            opening = findlast(o -> o.infector == target, state.continuation.buffers.openings)
            if opening !== nothing
                window = state.continuation.buffers.openings[opening]
                _note_window!(route, windows, window)
                _note_settled!(state, individuals(state)[target], all_ivs, (window,))
            end
            _meet_infected!(
                route, state, all_ivs, positions, windows, target, event_time, t1
            )
            given || (remaining[winner] -= 1)
            haskey(store, winner) && (store[winner].draw = NaN)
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
    # Protection can begin within the step, and a trace of someone it protects changes
    # nothing for the infections.
    if route isa _RecordedContacts && !isempty(protection)
        for id in cases
            _meet_protected!(
                route, state, all_ivs, positions, windows, protection, failed, id, t0, t1
            )
        end
    end
    empty!(state.continuation.buffers.queue)
    c = state.continuation::_RaceContinuation
    _compact_openings!(c.buffers.openings, t1)
    unwrapped = marker isa _StepMarker ? marker.transmission : marker
    state.continuation = _RaceContinuation(
        original.rts, c.members, c.contacts, c.introduction,
        original.watches, original.projections, c.max_generation, c.stopping_rules,
        c.capped_generation, c.max_time, c.buffers, c.may_block, c.cut_by_max_time,
        c.interventions, _StepMarker(unwrapped, infectors), c.introduced
    )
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
