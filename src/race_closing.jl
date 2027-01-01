# Close a window: the earliest of its `until` states' times, the intervention
# removal when the window opted into it, and a post-exposure abort, which ends
# the infection outright and so closes every route, opted in or not — the same
# reach as the `AbortedInfection` risk that blocks each route's transmission
# from that time on. Without this, a route whose only removal state is one an
# abort undoes (see `resolve_transitions!`) never closes, and the rejection
# sampler that redraws a blocked pair's next contact has no bound to redraw
# within.
function _route_close(ind, w::RouteWindow, interventions)
    route_interventions = filter(iv -> risk_applies(iv, w), interventions)
    return _route_close(
        ind, _time_keys(w.window.until), removed_by_interventions(w), route_interventions
    )
end

# The same from what the race reads off each route once: the keys of its
# `until` states and whether it is cut by intervention removal. A window's
# `until` is a tuple of any length, so reading it per case would leave the
# close time's type to be found at run time.
function _route_close(ind, keys, removable::Bool, interventions)
    t = _close_at(ind, keys)
    removable && (t = min(t, _intervention_removal_time(ind, interventions)))
    return min(t, infection_aborted_time(ind))
end

# The race's form of the above: every intervention as a typed tuple, with
# `applies` marking the ones that reach this route.
function _route_close(
        ind, keys, removable::Bool, interventions::Tuple, applies::AbstractVector{Bool}
    )
    t = _close_at(ind, keys)
    removable && (t = min(t, _intervention_removal_time(ind, interventions, applies)))
    return min(t, infection_aborted_time(ind))
end

# The one window of `_sellke_race!`'s `from`/`until`/`targets` shorthand. Reading
# a single-route model's infectious windows back out of a simulation for the
# likelihood uses the same window, and the simulator and the likelihood then
# close each case's window at the same time.
function shorthand_window(from, until)
    return RouteWindow(
        :transmission; from = something(from, :infection),
        until = something(until, ()), kernel = nothing
    )
end

# Whether a continuous-time model honours an intervention. Between the two seams
# these models have — the infectious window and the per-contact competing risk —
# an intervention is honoured when its effect is a removal (perfect isolation
# shortens the window), a per-contact block (leaky isolation, a vaccine's
# protection), or per-individual state written as each individual is initialised or
# as each case is resolved. That covers most of what an intervention does.
# `Scheduled` delegates to its wrapped intervention. The loop exposes the running
# clock and count (see `_settle_case!`), which its time and count gates read
# wherever the wrapped intervention takes effect.

"""
    supplies_contacts(model) -> Bool

Whether a model knows each case's contacts (its offspring, household members
or network neighbours), so that contact tracing, and actions that need a
case's contacts, have people to act on (see
[`trace_contacts!`](@ref EpiBranch.trace_contacts!)). True for the branching,
household, network and mass-action (`HomogeneousProcess`, `MixingProcess`)
processes and for a model written against
[`generate_offspring`](@ref) or [`contacts_of`](@ref). A model with a simulation loop of its own
answers `false` unless it declares otherwise, and one returning `true` must
pass a `contacts` function to [`sellke_race!`](@ref EpiBranch.sellke_race!).
"""
supplies_contacts(model::TransmissionModel) =
    !_has_own_method(simulate_once, typeof(model), TransmissionModel)

# Warn once per run about an intervention that cannot act on a model with a
# simulation loop of its own that names no contacts: one that traces, or
# proposes actions that need a case's contacts.
# Its hooks on the case itself, such as isolating it, still apply.
function _warn_contactless(model, interventions)
    supplies_contacts(model) && return nothing
    names = unique(
        String[
            string(nameof(typeof(_innermost(iv))))
                for iv in interventions
                if _reads_contacts(iv)
        ]
    )
    isempty(names) && return nothing
    @warn "$(nameof(typeof(model))) names no contacts, so $(join(names, ", ")) " *
        "has no contacts to trace or act on. What it does to each case itself " *
        "still applies."
    return nothing
end

# Tracing on the continuous-time path. A case's trace time follows from its own
# timeline, so it can only be stamped once the race has finalised that case —
# which is also the point at which its contacts are known. A neighbour already
# settled, whether infected earlier or finally missed by every proposal that
# reached it, is offered to tracing all the same: its own infection (if any) is
# already final, but its pending outgoing proposals are not, and are checked
# against every intervention's `competing_risk` when they are popped, exactly
# as `_trace_source!` below relies on for a case's own infector. Quarantining a
# settled neighbour this way still blocks what it has not yet gone on to
# transmit, and lets the ring grow through it to its own neighbours in turn —
# the walk below does not stop at one just because it is already settled.
#
# Tracing *backwards*, to the case's own (already-final) infector, is
# `_trace_source!` (in race_helpers.jl), which `SourceTracing` answers
# `traces_source` for.
#
# A ring (`ContactTracing(depth = 2)` and beyond) grows through every traced
# contact's own neighbours, settled or not. The race walks the model's own
# contact structure breadth-first, and asks `keep_active` which contacts the
# next hop starts from. The depth semantics and the `:_ring_remaining` budget
# behind them stay with `ContactTracing`, so a ring of another shape takes part
# by answering `keep_active` rather than by writing a state key this loop would
# have to recognise.
#
# `visited` stops a node being traced twice by two branches of one walk
# reaching it at once. Across walks nothing is suppressed: a node reached as a
# ring member, which later becomes an infected and eligible case in its own
# right, seeds its own fresh full-radius ring when the race settles it, which
# is the contract `ContactTracing` documents. Whether that second attempt
# happens at all is the eligibility policy's call, not this loop's.
# `tracing` is whether any intervention traces, which the race works out once.
# `contacts` is typed so the call specialises on it: a closure passed through
# unspecialised is put on the heap at every call, which is every settled case.
function _trace_from!(
        state, infector, interventions, contacts::C, pos,
        tracing = any(traces_contacts, interventions), moved = nothing
    ) where {C}
    contacts === nothing && return nothing
    tracing || return nothing
    return _walk_ring!(state, infector, interventions, contacts, pos, moved)
end

# The walk itself, which reports the members it offered to tracing. A ring
# wider than one hop reaches people the settled case does not neighbour, and
# the action layer has to be offered those too; which of them a tracing policy
# actually reached is its own business, and the layer reads that from them.
# When the trace moves a settled member's isolation earlier, the member is added to `moved`.
function _walk_ring!(
        state, infector, interventions, contacts::C, pos, moved = nothing
    ) where {C}
    visited = Set{Int}((infector.id,))
    # Concrete element types keep the `trace_contacts!` calls below statically
    # dispatched; `Individual` alone is a `UnionAll`.
    frontier = typeof(infector)[infector]
    hops = nothing
    while !isempty(frontier)
        src = popfirst!(frontier)
        pending = typeof(infector)[]
        not_before = typeof(infector.infection_time)[]
        timed = false
        for c in contacts(src.id, state)
            cid, t0 = c isa Tuple ? (c[1], c[2]) : (c, -Inf)
            timed |= c isa Tuple
            k = get(pos, cid, 0)
            (k == 0 || cid in visited) && continue
            # A contact tracing reaches is "reached by an intervention" (see
            # `EpiBranch.lazily_populate!`), whether or not transmission ever
            # proposed them one: realise it now, before `trace_contacts!`
            # below can write to it.
            push!(pending, _realised!(state, cid))
            push!(not_before, t0)
        end
        isempty(pending) && continue
        # `src` is the walk's own root only on the first pop; every later one
        # reached the frontier through `keep_active`, so an infected `src`
        # here is a ring member passed through, not a fresh case settling on
        # its own account. `_trace_pair!` reads this to trace from such a
        # `src` as a ring member only, rather than reseeding.
        hopped = src !== infector
        if hopped
            src.state[:_ring_hop] = true
            src.state[:_walk_origin] = infector.id
        end
        isolated_from = moved === nothing ? nothing : map(_recorded_isolation_time, pending)
        for iv in interventions
            if timed
                trace_contacts!(iv, state, src, pending, not_before)
            else
                trace_contacts!(iv, state, src, pending)
            end
        end
        if hopped
            delete!(src.state, :_ring_hop)
            delete!(src.state, :_walk_origin)
        end
        # A contact infected before `src` has already settled. Its
        # interventions were resolved without this trace.
        for ind in pending
            is_settled(state, ind) || continue
            for iv in interventions
                on_late_trace!(iv, ind, state)
            end
        end
        if moved !== nothing
            for (ind, from) in zip(pending, isolated_from)
                is_settled(state, ind) && _recorded_isolation_time(ind) < from &&
                    push!(moved, ind)
            end
        end
        for ind in pending
            push!(visited, ind.id)
        end
        # Which of them the ring grows from is the intervention's call. `is_new`
        # marks contacts a generation step created, and the race has no
        # generations, so it is all false.
        is_new = falses(length(pending))
        nhop = (hops === nothing ? 0 : hops[src.id]) + 1
        for ind in pending
            ind.state[:_walk_hops] = nhop
        end
        for iv in interventions
            for id in keep_active(iv, state, pending, is_new)
                k = get(pos, id, 0)
                k == 0 && continue
                hops === nothing && (hops = Dict{Int, Int}(infector.id => 0))
                haskey(hops, id) && continue
                hops[id] = nhop
                push!(frontier, individuals(state)[id])
            end
        end
        for ind in pending
            delete!(ind.state, :_walk_hops)
        end
    end
    delete!(visited, infector.id)
    return visited
end

"""
Whether `state.transitions` can ever set a finite `susceptible_again_time`,
the one way a continuous-time race is told a settled host becomes a target
again (see [`HostImmunity`](@ref EpiBranch.HostImmunity)). Read from
`state.transitions` rather than taken as a keyword, so every model built on
`_sellke_race!` gets reinfection for free the moment its `progression`
declares a `:susceptible_again` step, with no extra bookkeeping cost where it
does not.

A step is read through [`produced_states`](@ref): the progression allows
reinfection when any step declares `:susceptible_again`, whatever its
`probability`. A custom step that sets `susceptible_again_time` without
declaring the state is ignored.
"""
function _allows_reinfection(state)
    return any(t -> :susceptible_again in produced_states(t), state.transitions)
end
