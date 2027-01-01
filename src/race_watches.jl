# Keep a record to compare against later. A projection may hand back a mutable
# history that an intervention appends to in place, which would then compare
# equal to itself and hide the change, so anything that is not plain bits is
# copied. The usual named tuple of numbers is bits and is kept as it stands.
_remember(record) = isbits(record) ? record : deepcopy(record)

# A member's value of one watched key. An absent key reads as `_ABSENT`, which
# no state value can equal, so a key an intervention writes for the first time
# counts as a move.
_watched_value(ind::Individual, key::Symbol) = get(ind.state, key, _ABSENT)

# Nothing is watched when no kernel declares a record, so there is no snapshot.
_refresh_host!(::Nothing, watched_keys, ind::Individual, k) = nothing
function _refresh_host!(snapshot, watched_keys, ind::Individual, k)
    for (ki, key) in enumerate(watched_keys)
        snapshot[ki, k] = _remember(_watched_value(ind, key))
    end
    return nothing
end

# A race with fixed kernels has no host records to watch. Dispatching on
# absent declarations keeps the unused watch buffers and snapshots out of setup.
function _race_watch(state, members, rts, ::Nothing, ::Nothing)
    return (;
        watch = nothing, snapshot = nothing, watched_keys = (), key_routes = (),
        route_projections = map(_ -> nothing, rts), full_snapshot = nothing,
        live_route = map(_ -> false, rts), live = false,
    )
end

function _race_watch(state, members, rts, watches, projections)
    m = length(members)
    route_keys = _route_watch_keys(watches, length(rts))
    watched_keys = _watched_union(route_keys)
    # A route with a live projection is tracked even when it watches nothing:
    # declaring no key is a claim that nothing can move its hazard, and the
    # race holds the kernel to that claim (`_check_undeclared_read!`) rather
    # than drawing from it unchecked.
    route_projections = _route_projections(projections, length(rts))
    live_route = Bool[
        !isempty(route_keys[ri]) || route_projections[ri] !== nothing
            for ri in eachindex(route_keys)
    ]
    live = any(live_route)
    key_routes = [
        [ri for ri in eachindex(route_keys) if key in route_keys[ri]]
            for key in watched_keys
    ]
    # What each watched key held on each member when contacts were last drawn
    # from it. A key can change type as well as value (a date that was absent
    # until a dose), so the store takes anything. A live kernel needs every
    # member's starting record, so a lazily populated model (see
    # `EpiBranch.lazily_populate!`) realises its whole population here rather
    # than only the people the outbreak reaches: watching a record and
    # creating people as the outbreak needs them do not mix.
    snapshot = live ?
        Any[
            _remember(_watched_value(_realised!(state, id), key))
            for key in watched_keys, id in members
        ] : Matrix{Any}(undef, 0, 0)
    # The full record each route's projection read last from a host with a
    # pending or future draw, kept only for a route that has one.
    full_snapshot = [
        proj === nothing ? Any[] : Any[nothing for _ in 1:m] for proj in route_projections
    ]

    watch = _LiveWatch(live ? m : 0, length(rts))
    return (;
        watch, snapshot, watched_keys, key_routes, route_projections,
        full_snapshot, live_route, live,
    )
end

# The keys each route's kernel declares. A model gives one tuple per route, in
# route order; `nothing` is a model with no live kernel at all.
function _route_watch_keys(watches, nroutes::Int)
    watches === nothing && return [() for _ in 1:nroutes]
    keys = [Tuple(w) for w in watches]
    length(keys) == nroutes || throw(
        ArgumentError(
            "`watches` must name the watched records of each of the $nroutes " *
                "routes (got $(length(keys)))"
        )
    )
    for ks in keys
        all(k -> k isa Symbol, ks) || throw(
            ArgumentError("`watches` must name `individual.state` keys as `Symbol`s")
        )
    end
    return keys
end

function _watched_union(route_keys)
    declared = Symbol[]
    for ks in route_keys, key in ks
        key in declared || push!(declared, key)
    end
    return declared
end

# The projection each route's kernel reads through, one per route in route
# order, or `nothing` for a route with no live kernel. Mirrors
# `_route_watch_keys`, since the race checks a kernel's `watches` against what
# its own projection actually reads.
function _route_projections(projections, nroutes::Int)
    projections === nothing && return fill(nothing, nroutes)
    projs = collect(projections)
    length(projs) == nroutes || throw(
        ArgumentError(
            "`projections` must name the projection of each of the $nroutes " *
                "routes (got $(length(projs)))"
        )
    )
    return projs
end

# The hosts whose records a pending or future draw of a live kernel reads: the
# infectors of openings still open and the unsettled members those openings
# reach. Only these are compared after a case settles, each once however many
# openings read it, so the check costs what is in play rather than the whole
# population.
struct _LiveWatch
    open::Vector{Int}              # openings still open
    source::Vector{Int}            # each opening's infector, by position
    reach::Vector{Vector{Int}}     # the members each opening reached when drawn
    as_infector::Vector{Int}       # open openings each member is the infector of
    as_target::Vector{Int}         # open openings that reached each member
    tracked::Vector{Int}           # members any open opening reads
    slot::Vector{Int}              # each member's place in `tracked`, or 0
    opened_by::Vector{Vector{Int}} # the openings each member made
    reached_by::Vector{Vector{Int}} # the openings that reached each member
    # Members whose records moved at this case, per route: a route hears only
    # about the keys its own kernel declared.
    moved::Vector{Vector{Int}}
end
# The seeds' opening has no infector and a fixed kernel, so it is never watched.
function _LiveWatch(m::Int, nroutes::Int)
    return _LiveWatch(
        Int[], [0], [Int[]], zeros(Int, m), zeros(Int, m), Int[], zeros(Int, m),
        [Int[] for _ in 1:m], [Int[] for _ in 1:m], [Int[] for _ in 1:nroutes]
    )
end

function _track!(w::_LiveWatch, k)
    w.slot[k] == 0 || return nothing
    push!(w.tracked, k)
    w.slot[k] = length(w.tracked)
    return nothing
end

function _untrack_at!(w::_LiveWatch, idx)
    k = w.tracked[idx]
    moved = pop!(w.tracked)
    if idx <= length(w.tracked)
        w.tracked[idx] = moved
        w.slot[moved] = idx
    end
    w.slot[k] = 0
    return nothing
end

# Every opening takes a slot, so an opening's position in `openings` is its
# position here. A route neither watching a key nor holding a projection
# takes its slot and no more: its contacts are never redrawn and nothing of
# its hosts is read.
# Absent watch declarations have no opening records to retain.
_watch_opening!(::Nothing, infector, watched::Bool) = nothing
function _watch_opening!(w::_LiveWatch, infector, watched::Bool)
    push!(w.source, infector)
    push!(w.reach, Int[])
    watched || return nothing
    push!(w.open, length(w.reach))
    push!(w.opened_by[infector], length(w.reach))
    w.as_infector[infector] += 1
    return _track!(w, infector)
end

function _watch_target!(w::_LiveWatch, opening, k)
    push!(w.reach[opening], k)
    push!(w.reached_by[k], opening)
    w.as_target[k] += 1
    return _track!(w, k)
end

# Whether a host record that a pending or future draw reads has moved since
# contacts were last drawn from it, updating the remembered records as it goes
# and listing the members that moved in `w.moved`.
# The settled case's own record is brought up to date without counting as a
# move: contacts to it are settled, and its own contacts are drawn after this
# check.
function _records_changed!(
        snapshot, watched_keys, key_routes, state, members, case, now,
        w::_LiveWatch, openings, processed,
        full_snapshot = nothing, route_projections = nothing, route_names = nothing
    )
    # `case == 0` is a deferred action's own event, which settles nobody: it
    # has no position of its own to pre-stamp against its own writes, and the
    # scan below, over every tracked host, already covers whomever it wrote to.
    case == 0 || _refresh_host!(snapshot, watched_keys, individuals(state)[members[case]], case)
    kept = 0
    for oi in w.open
        if openings[oi].close_t >= now
            kept += 1
            w.open[kept] = oi
        else
            w.as_infector[w.source[oi]] -= 1
            for k in w.reach[oi]
                w.as_target[k] -= 1
            end
            empty!(w.reach[oi])
        end
    end
    resize!(w.open, kept)
    for list in w.moved
        empty!(list)
    end
    idx = 1
    any_moved = false
    while idx <= length(w.tracked)
        k = w.tracked[idx]
        if w.as_infector[k] == 0 && (processed[k] || w.as_target[k] == 0)
            _untrack_at!(w, idx)
            continue
        end
        ind = individuals(state)[members[k]]
        # The routes this host's own moved keys already explain, so the
        # undeclared-read check below compares only a route none of them
        # cover.
        host_moved = Int[]
        for (ki, key) in enumerate(watched_keys)
            current = _watched_value(ind, key)
            isequal(snapshot[ki, k], current) && continue
            snapshot[ki, k] = _remember(current)
            any_moved = true
            # The member's keys are compared together, so a route it is already
            # listed for is listed once however many of its keys moved.
            for ri in key_routes[ki]
                list = w.moved[ri]
                (isempty(list) || last(list) != k) && push!(list, k)
                ri in host_moved || push!(host_moved, ri)
            end
        end
        _check_undeclared_read!(
            full_snapshot, route_projections, route_names, w, openings,
            ind, k, now, processed, host_moved
        )
        idx += 1
    end
    return any_moved
end

# The live routes currently reading `k`'s record: those of an open opening it
# is the infector of, and, while it has not settled, those of an open opening
# that reached it. A route not in this list has nothing of its projection to
# compare here.
function _live_routes(w::_LiveWatch, openings, k, now, processed)
    routes = Int[]
    for oi in w.opened_by[k]
        openings[oi].close_t >= now || continue
        openings[oi].route in routes || push!(routes, openings[oi].route)
    end
    if !processed[k]
        for oi in w.reached_by[k]
            openings[oi].close_t >= now || continue
            openings[oi].route in routes || push!(routes, openings[oi].route)
        end
    end
    return routes
end

# A kernel's `watches` is a claim that nothing else its projection reads can
# move. Re-project every live route still reading `k` and compare against
# what it read last; a route whose own declared keys (`host_moved`) already
# cover `k` is skipped, since it redraws regardless, but a mismatch on any
# other route means the claim was false, and the race throws naming it rather
# than drawing from a hazard that went stale unnoticed.
function _check_undeclared_read!(
        full_snapshot, route_projections, route_names, w::_LiveWatch, openings,
        ind, k, now, processed, host_moved
    )
    route_projections === nothing && return nothing
    for ri in _live_routes(w, openings, k, now, processed)
        proj = route_projections[ri]
        proj === nothing && continue
        # Resynced on every pass, whether this route redraws `k` or not, so a
        # later pass compares against what the route last read rather than
        # what it read when it first drew from this host.
        current = _remember(proj(ind))
        previous = full_snapshot[ri][k]
        full_snapshot[ri][k] = current
        (ri in host_moved || isequal(previous, current)) && continue
        on_route = route_names === nothing ? "" : " on route :$(route_names[ri])"
        throw(
            ArgumentError(
                "a PairKernel$on_route reads a record that changed although " *
                    "none of its declared `watches` did; declare the key it reads"
            )
        )
    end
    return nothing
end

_link(p::_Pending, chain) = _Pending(p.opening, chain, p.time, p.queued)

# The largest member position popped at the current clock since opening `oi`
# was made. The number of openings only grows, so the pops since then are the
# last ones in `pops`.
function _passed_since(pops, passed, oi)
    isempty(pops) && return 0
    first(pops[1]) >= oi && return passed
    since = 0
    for k in length(pops):-1:1
        made, position = pops[k]
        made < oi && break
        since = max(since, position)
    end
    return since
end

# A pair's contact interval under its kernel scaled by the multiplier `m`, given
# that it exceeds `after`; infinite when no mass lies beyond.
function _draw_beyond(rng::AbstractRNG, kernel, m::Real, after)
    ls = logccdf(kernel, after)
    isfinite(ls) || return oftype(float(after), Inf)
    return _draw_below(rng, kernel, m, ls)
end

# A record that moved changes only the pairs it enters: those of an open opening
# whose infector moved, and those reaching a moved member that has not settled,
# or that has but can still be reinfected (see `reinfects` in `_propose_along!`).
# Their contacts are drawn again from the hazards now in force, conditioned on
# the exposure already elapsed, and every other proposal stands, external
# introductions included. A pair with no pending proposal is drawn again too:
# its earlier draw may have fallen past the window, which a new record can
# change. Fixed kernels never take this path. Returns how many proposals it
# unlinked.
function _redraw_moved!(
        queue, proposals, head, best, represents, w::_LiveWatch,
        openings, processed, pos, rts, state, now, pops, passed, rng, reinfects
    )
    # Opening => the members whose pairs with it are drawn again, or `nothing`
    # for all of them.
    redo = Dict{Int, Union{Nothing, Set{Int}}}()
    for (ri, moved) in enumerate(w.moved)
        for k in moved
            for oi in w.opened_by[k]
                openings[oi].route == ri || continue
                openings[oi].close_t >= now && (redo[oi] = nothing)
            end
            processed[k] && !reinfects && continue
            for oi in w.reached_by[k]
                openings[oi].route == ri || continue
                openings[oi].close_t >= now || continue
                members_hit = get!(Set{Int}, redo, oi)
                members_hit === nothing || push!(members_hit, k)
            end
        end
    end
    redoes(oi, j) = haskey(redo, oi) && (redo[oi] === nothing || j in redo[oi])
    hit = Set{Int}()
    for (oi, members_hit) in redo
        for j in (members_hit === nothing ? w.reach[oi] : members_hit)
            (processed[j] && !reinfects) || push!(hit, j)
        end
    end
    # Unlink the proposals drawn again, keeping the rest in order.
    unlinked = 0
    for j in hit
        q = head[j]
        head[j] = 0
        last = 0
        while q != 0
            proposal = proposals[q]
            next_q = proposal.chain
            if !redoes(proposal.opening, j)
                last == 0 ? (head[j] = q) : (proposals[last] = _link(proposals[last], q))
                last = q
            else
                unlinked += 1
            end
            q = next_q
        end
        last == 0 || (proposals[last] = _link(proposals[last], 0))
        best[j] = oftype(best[j], Inf)
        represents[j] = 0
    end
    # A record change at this clock governs contacts at this clock too, so a
    # pair is drawn again given no contact strictly before `now`, and a contact
    # due at `now` under the new hazard, an atom there, stays due. That holds
    # only for pairs the race has not yet resolved at this clock: a pair whose
    # member sits at or below a position popped at `now` since its opening was
    # made has had its contact at `now` resolved, and is drawn given no contact
    # up to and including `now`. Contact times are stored as `open_t + dt`, and the exposure recomputed as `now - open_t`
    # can be off by the clock's resolution, so the draw starts `slack` early and
    # is then carried past any contact whose stored time falls before `now`.
    slack = 2 * eps(float(now))
    # In opening order, so that what the race draws depends on the records that
    # moved and not on the order the bookkeeping happened to visit them in.
    for oi in sort!(collect(keys(redo)))
        members_hit = redo[oi]
        opening = openings[oi]
        source = individuals(state)[opening.infector]
        passed_since = _passed_since(pops, passed, oi)
        for (id, kernel) in _on_route((_, t) -> t(opening.infector, state), rts, opening.route)
            j = get(pos, id, 0)
            (j == 0 || (processed[j] && !reinfects)) && continue
            members_hit === nothing || j in members_hit || continue
            m = source.infectiousness * individuals(state)[id].susceptibility
            m <= 0 && continue
            pair_rng = stream(rng, (opening.infector, id), (:contact, opening.route))
            lower = now - opening.open_t - slack
            dt = lower <= 0 ? _traits_scaled_draw(pair_rng, kernel, m) :
                _draw_beyond(pair_rng, kernel, m, lower)
            # The next contact after one in the past is the same hazard
            # conditioned on falling later. The draw is therefore exact given
            # no contact before `now`, or none up to it once `now` is resolved.
            resolved = j <= passed_since
            while opening.open_t + dt < now || (resolved && opening.open_t + dt == now)
                dt = _draw_beyond(pair_rng, kernel, m, dt)
            end
            candidate = opening.open_t + dt
            candidate < opening.close_t || continue
            _propose!(
                queue, proposals, head, best, represents, j, oi, candidate, true
            )
        end
    end
    # Each member's earliest proposal, kept or new, takes its place in the heap.
    for j in hit
        _requeue!(queue, proposals, head, best, represents, j)
    end
    return unlinked
end

# After the case at position `case` settled at `now` (0 for a deferred action's
# own event), redraw the pending contacts of any record that moved, and
# compact the proposals once enough of them are orphaned. Returns the updated
# orphan count.
function _redraw_if_moved!(
        orphans, case, now, queue, proposals, head, best, represents,
        snapshot, watched_keys, key_routes, state, members, watch,
        openings, processed, full_snapshot, route_projections,
        route_names, pos, rts, pops, passed, rng, reinfects
    )
    _records_changed!(
        snapshot, watched_keys, key_routes, state, members,
        case, now, watch, openings, processed,
        full_snapshot, route_projections, route_names
    ) || return orphans
    orphans += _redraw_moved!(
        queue, proposals, head, best, represents,
        watch, openings, processed, pos, rts, state, now, pops, passed, rng,
        reinfects
    )
    if orphans > max(length(members), length(proposals) ÷ 2)
        _compact_proposals!(queue, proposals, head, best, represents, processed, reinfects)
        orphans = 0
    end
    return orphans
end

# Rebuild `proposals` and the heap from the proposals still linked to members
# that have not settled, dropping those a redraw unlinked and those to members
# already settled. Each member keeps its proposals in order, and only its
# earliest goes back in the heap: an entry for any other is skipped when popped,
# and a blocked contact requeues the next earliest. A settled member's chain is
# kept too when `reinfects`, since a proposal to them held back by
# `HostImmunity` is still due once they wane, not abandoned.
#
# A deferred action owns an event (`member == 0`) that names no proposal
# this walk knows how to rebuild. It is saved here and put straight back
# once the queue holds everything else again; left alone, `empty!(queue)`
# below would drop it on the floor with its `effect!` never run.
function _compact_proposals!(queue, proposals, head, best, represents, processed, reinfects = false)
    deferred = eltype(queue.heap)[]
    _each_event(e -> e.member == 0 && push!(deferred, e), queue)
    kept = empty(proposals)
    empty!(queue)
    for j in eachindex(head)
        q = head[j]
        head[j] = 0
        representative = 0
        last = 0
        while (reinfects || !processed[j]) && q != 0
            proposal = proposals[q]
            push!(kept, _Pending(proposal.opening, 0, proposal.time, false))
            id = length(kept)
            last == 0 ? (head[j] = id) : (kept[last] = _link(kept[last], id))
            q == represents[j] && (representative = id)
            last = id
            q = proposal.chain
        end
        represents[j] = representative
        if representative != 0
            kept[representative] = _queue(kept[representative])
            _enqueue!(queue, _Event(best[j], j, representative))
        end
    end
    copy!(proposals, kept)
    foreach(e -> _enqueue!(queue, e), deferred)
    return nothing
end
