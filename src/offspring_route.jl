# ── Branching processes on the race ──────────────────────────────────
#
# A branching process names no population in advance: each case creates its
# own contacts, as many as its offspring distribution draws, each timed from
# the case's window. On the race that is a route which creates the case's
# contacts when the case settles (`_mint!`) and proposes each one once. The
# race then decides them in time order with the rest, so a contact infected
# earlier than another case's contact is settled first whichever generation
# either belongs to, and the population grows as the race runs.
#
# A contact is one exposure, not a pair that goes on meeting, so a blocked
# contact is lost: the route offers no pair kernel to draw a later contact
# from. Its built-in risks are those of a single exposure. The contact's
# susceptibility and the infector's infectiousness each block it with one
# minus their value, and a finite population blocks it with the share already
# infected.

# Who drew the contact at a place, on which window, of which type (0 in a
# single-type process), and when it falls: read together when the place
# becomes a person, so they are kept together.
struct _Drawn{T <: Real}
    infector::Int
    route::Int
    type::Int
    time::T
    place::Int                 # among the infector's draws on this window
end

# The race's members for a branching process: a place for every contact drawn.
# A place becomes a person only when something needs one: when the race comes
# to decide the contact's infection, or earlier when tracing or an
# intervention's actions reach it. Creating every contact as its infector
# settles would leave each one to be read again long after, in time order, once
# it is far out of cache. Places are in the order contacts were drawn, and the
# index cases hold the first ones.
mutable struct _Tree{T <: Real} <: AbstractVector{Int}
    ids::Vector{Int}           # the person at each place, 0 until there is one
    places::Vector{Int}        # each person's place
    drawn::Vector{_Drawn{T}}   # temporary records for unresolved contacts
    slots::Vector{Int}        # draw slot: negative when queued, zero when resolved
    free::Int                # head of the recycled draw records
    untils::Vector{Tuple}      # each window's `until` states
    tagged::Vector{Bool}       # whether that window has any
    traced::Vector{Bool}       # whether that window limits who tracing can name
    traceable::Vector{Float64} # per-window probability that a contact is nameable
    excluded::Vector{Bool}     # place born past its infector's window, kept for `_finish!`
end

function _Tree{T}() where {T}
    return _Tree{T}(Int[], Int[], _Drawn{T}[], Int[], 0, Tuple[], Bool[], Bool[], Float64[], Bool[])
end

# A tree with the index cases at the first places, reusing one this task has
# grown before, for the reason `_RaceBuffers` gives.
function _take_tree(
        ::Type{T}, n_initial::Int, untils, traced = map(_ -> false, untils),
        traceable = map(_ -> 1.0, untils)
    ) where {T}
    tree = _take_pooled!(_Tree{T})
    copyto!(resize!(tree.slots, n_initial), 1:n_initial)
    tree.free = 0
    copyto!(resize!(tree.ids, n_initial), 1:n_initial)
    copyto!(resize!(tree.places, n_initial), 1:n_initial)
    fill!(resize!(tree.drawn, n_initial), _Drawn(0, 0, 0, zero(T), 0))
    fill!(resize!(tree.excluded, n_initial), false)
    append!(empty!(tree.untils), untils)
    append!(empty!(tree.tagged), map(u -> !isempty(u), untils))
    append!(empty!(tree.traced), traced)
    append!(empty!(tree.traceable), traceable)
    return tree
end
Base.size(t::_Tree) = (length(t.ids),)
Base.@propagate_inbounds Base.getindex(t::_Tree, k::Int) = t.ids[k]
_member_positions(t::_Tree) = t.places
# Each place is a single exposure. Blocking it loses that contact entirely.
_proposal_fallback(::_Tree) = false
# A contact is listed on its infector when drawn, so the recorder need not log it.
_logs_blocked(::_Tree, source, ind) = false
# At race start the tree holds exactly the index cases, so this offers them
# the population's actions; each contact is offered them again when it is
# created.
_population_members(t::_Tree) = copy(t.ids)

# A new place for a contact `infector` drew on window `route`, at `time`.
function _place!(tree::_Tree, race, infector, time, type_idx, route, place)
    push!(tree.ids, 0)
    drawn = _Drawn(infector.id, route, type_idx, time, place)
    slot = tree.free
    if slot == 0
        push!(tree.drawn, drawn)
        slot = length(tree.drawn)
    else
        tree.free = tree.drawn[slot].infector
        tree.drawn[slot] = drawn
    end
    push!(tree.slots, slot)
    push!(tree.excluded, false)
    push!(race.processed, false)
    race.may_block && push!(race.head, 0)
    return length(tree.ids)
end

# A tree contact has one proposal, so no competing representative or persistent
# opening is needed. The contact already records its infector and route.
_stale_proposal(tree::_Tree, processed, represents, j, p) = false
function _discard_proposal!(tree::_Tree, best, j)
    _release_draw!(tree, j)
    return nothing
end
_settled_proposal!(tree::_Tree, j) = _release_draw!(tree, j)
function _release_draw!(tree::_Tree{T}, j) where {T}
    slot = abs(tree.slots[j])
    slot == 0 && return nothing
    # A released record links to the next free slot through its infector field.
    tree.drawn[slot] = _Drawn(tree.free, 0, 0, zero(T), 0)
    tree.free = slot
    tree.slots[j] = 0
    return nothing
end
function _event_opening(tree::_Tree, event, openings, proposals, may_block)
    drawn = tree.drawn[event.ref]
    return _RouteOpening(drawn.infector, drawn.route, zero(event.time), oftype(event.time, Inf))
end
_store_opening!(tree::_Tree, openings, infector, route, open_t, close_t) = route
function _propose_member!(tree::_Tree, race, k, opening_id, t)
    t < oftype(t, Inf) || return nothing
    tree.slots[k] = -tree.slots[k]
    _enqueue!(race.queue, _Event(t, k, -tree.slots[k]))
    return nothing
end

# The person at place `k`, created now if there is none yet. The interventions
# set up their state on them, as on anyone created. A place already born is
# revisited once its queued event is popped; if a cut the race was kept to
# continue marked it undecided in between, its drawn time goes back first, so
# a risk that blocks the proposal restores the real time rather than that
# mark.
_member!(tree::_Tree, race, k) = _birth!(tree, race, k)
function _birth!(tree::_Tree, race, k)
    (; state) = race
    if tree.ids[k] != 0
        contact = individuals(state)[tree.ids[k]]
        slot = tree.slots[k]
        slot != 0 && isnan(contact.infection_time) &&
            (contact.infection_time = tree.drawn[abs(slot)].time)
        return contact
    end
    drawn = tree.drawn[abs(tree.slots[k])]
    parent = individuals(state)[drawn.infector]
    place = (drawn.route, drawn.place)
    contact = drawn.type == 0 ? make_contact!(state, parent, drawn.time; place) :
        make_contact!(state, parent, drawn.time; type_idx = drawn.type, place)
    contact.generation = parent.generation + 1
    tree.tagged[drawn.route] && _tag_window!(contact, tree.untils[drawn.route])
    if tree.traced[drawn.route]
        contact.state[:_window] = drawn.route
        # Drawn once here; every later reading of the contacts then agrees.
        p = tree.traceable[drawn.route]
        contact.state[:_named] = p >= 1 || rand(stream(state.rng, contact.id, :traceable)) < p
    end
    tree.ids[k] = contact.id
    push!(tree.places, k)
    isempty(race.interventions) && return contact
    _initialise!(race.interventions, contact, state)
    _apply_population_actions!(state, race.interventions, (contact.id,))
    _apply_creation_actions!(state, race.creating, contact)
    return contact
end

# One infectiousness window of a branching process as a route, numbered
# `route`. `pending` holds the contiguous places the settling case just drew
# until the race proposes them. `reached` holds the places drawn for
# people a tracing ring reached before they settled, by person, until they do.
mutable struct _Offspring{W <: Infectiousness, T <: Real}
    window::W
    route::Int
    tree::_Tree{T}
    pending::UnitRange{Int}
    draw_start::Int            # first place of the draw in progress
    reached::Dict{Int, UnitRange{Int}}
    n_types::Int
end
function _Offspring(window::Infectiousness, route::Int, tree::_Tree{T}, n_types::Int) where {T}
    return _Offspring(
        window, route, tree, 1:0, 1, Dict{Int, UnitRange{Int}}(), n_types
    )
end

# The window the race closes this route on: the window's own `until` states,
# and removal by an intervention, which a branching process applies on every
# route unless an intervention's `risk_applies` narrows that to the window's
# own `name` (see `OnRoutes`).
function _offspring_window(w::Infectiousness)
    return RouteWindow(
        w.name; until = w.until, kernel = nothing
    )
end

_queues_arrivals(::_Tree) = false
function _resume_arrivals!(tree::_Tree{T}, race, rts, times, live) where {T}
    (; state) = race
    n_types = last(first(rts)).n_types
    for t in times
        ind = only(
            add_individuals!(
                state, 1, race.interventions; n_types, infection_time = t
            )
        )
        ind.state[:infection_route] = :arrival
        _apply_population_actions!(state, race.interventions, (ind.id,))
        k = _place!(tree, race, (; id = 0), zero(T), 0, 0, 0)
        tree.ids[k] = ind.id
        push!(tree.places, k)
        _propose_member!(tree, race, k, 0, T(t))
    end
    return nothing
end

# A contact made by a branching process exists nowhere else, so no other case
# can reach it: the route names no targets, and no pair kernel to redraw from.
(::_Offspring)(infector_id, state) = ()
_target_kernel(::_Offspring, infector_id, target_id, state) = nothing

_route_open(o::_Offspring, ind, w::RouteWindow) = _window_open_time(ind, o.window)
_route_may_block(::_Offspring) = true
_route_builtin_blocks(::_Offspring) = _offspring_builtin_risk_blocks

# The contact was registered on its infector when it was created, and a
# branching process names no route.
_record_infection!(::_Offspring, infector, ind, w, named) = nothing

# Remove a contact that the race found was never made from the contacts of its
# infector.
_withdraw_contact!(::_Offspring, race, parent, contact) = _unmake_contact!(parent, contact)

# Whether the sources that stop the meeting itself certainly block the contact
# `ind` drew at `t`, so that it was never a contact. Only a block that is
# already in force and certain counts. It is read from the risks of the
# interventions without a draw, and the race decides the probabilistic blocks
# when it reaches the contact. A contact that comes after the infector's
# isolation can therefore be left out before tracing reaches it.
function _certainly_prevented(o::_Offspring, race, ind, contact, t, window)
    (; state) = race
    for iv in race.interventions
        prevents_contact(iv) && risk_applies(iv, window) || continue
        for risk in _iter_risks(competing_risk(iv, ind, contact, state))
            _in_force_certainly(risk, t) && t < risk.release_time && return true
        end
    end
    return false
end

# Take the place `k`, born as a contact of `ind`, back out of the outbreak if
# `_certainly_prevented`. Its draw is released, which stops the race proposing it.
function _drop_if_prevented!(o::_Offspring, race, ind, k)
    isempty(race.interventions) && return false
    slot = o.tree.slots[k]
    slot == 0 && return false
    contact = race.state.individuals[o.tree.ids[k]]
    _is_withdrawn(contact) && return false
    t = o.tree.drawn[abs(slot)].time
    _certainly_prevented(o, race, ind, contact, t, _offspring_window(o.window)) ||
        return false
    _unmake_contact!(ind, contact)
    _release_draw!(o.tree, k)
    return true
end

function _offspring_builtin_risk_blocks(parent, contact, state, transmission_time)
    pop_suscept = _after_vaccination(
        susceptible_fraction(state, contact), get(state.scratch, _MASS_LEDGERS_KEY, nothing),
        state, contact, transmission_time
    )
    pop_suscept <= 0.0 && return true
    pop_suscept < 1.0 &&
        rand(stream(state.rng, (parent.id, contact.id), :population_susceptible)) > pop_suscept &&
        return true
    return _builtin_risk_blocks(parent, contact, state, transmission_time)
end

# Draw the settling case's contacts on this window, or take those a tracing
# ring already drew for it.
function _mint!(o::_Offspring, race, ind, max_generation)
    if !isempty(o.reached)
        reached = pop!(o.reached, ind.id, nothing)
        reached === nothing || return (o.pending = reached)
    end
    o.pending = _draw_contacts!(o, race, ind, max_generation, false)
    return nothing
end

"""
    reads_settled_state(x) -> Bool

Whether an offspring specification or a generation time `x` can read anything
settling a case writes: a time a [`Transition`](@ref) records, a value an
intervention sets, or the state of the whole outbreak, such as its case count.
A branching process asks this before a ring of contact tracing reaches a
person whose infection is not yet decided. If neither the window's offspring
nor its generation time reads settled state, the person's contacts are drawn
then and the ring grows through them, whether or not the person is infected.
Otherwise they are drawn only once the person settles as a case, so the ring
stops at a ring member who is never infected.

The default is `true`, the safe answer for a function, which may read
anything. A `Distribution`, a [`MultiTypeOffspring`](@ref) (which reads only
the case's type, set when it is created), a [`ClusterMixed`](@ref) (which
reads its parent's draw) and no generation time answer `false`. An offspring
specification of your own that draws from nothing settling writes declares
`EpiBranch.reads_settled_state(::YourOffspring) = false`.

A model written against [`generate_offspring`](@ref) is asked the same
question, and declares `EpiBranch.reads_settled_state(::YourModel) = false` when
its count draws from nothing settling writes; its generation time is asked as
well. A model written against [`contacts_of`](@ref) is asked it too. If it
declares `EpiBranch.reads_settled_state(::YourModel) = false`, a ring that
reaches a person not yet settled calls `contacts_of` for them then, as though
they were infected at time 0, and grows through the people it names, whether or
not the person is infected. If the person settles as a case, those are the
people they expose, each at the time `contacts_of` gave plus their infection
time. Otherwise the ring grows past a person only once they settle as a case.
"""
reads_settled_state(_) = true
reads_settled_state(::Distribution) = false
reads_settled_state(::MultiTypeOffspring) = false
reads_settled_state(::NoGenerationTime) = false

# Whether a window's contacts can be drawn for a person before it settles.
_draws_before_settling(w::Infectiousness) =
    !reads_settled_state(w.offspring) && !reads_settled_state(w.kernel)

# What tracing and the interventions' actions read as a case's contacts. The
# settling case's contacts are created as people, since tracing writes to them
# before their infection is decided. A ring that grows through people who have
# not settled needs their contacts too, which a branching process draws only
# when a case settles. The walk draws them when it reaches such a person whose
# window opens at a time already known, such as its potential infection time,
# and they are the contacts that person goes on to expose if it is infected
# later. An uninfected person exposes none of them, since only infected people
# transmit. A window that opens on a later state has no time yet, and one whose
# draws may read what settling writes must wait for it. Then none of the
# person's windows is drawn early: all are drawn when it settles, and the ring
# grows through them then.
function _case_contacts(
        contacts, rts::Tuple{Vararg{Tuple{RouteWindow, _Offspring}}}, race, max_generation
    )
    return function (id, state)
        ind = individuals(state)[id]
        settled = race.processed[first(rts)[2].tree.places[id]]
        early = !settled && _draws_early(rts, ind)
        for (_, o) in rts
            if settled
                for k in o.pending
                    _birth!(o.tree, race, k)
                    _drop_if_prevented!(o, race, ind, k)
                end
            elseif early && !haskey(o.reached, id)
                o.reached[id] = _draw_contacts!(o, race, ind, max_generation, true)
            end
        end
        return contacts(id, state)
    end
end

_limits_tracing(w::Infectiousness) = w.traceable < 1 || w.contacts_from !== :infection

# A case's contacts for tracing, each with the time from which it can be sought;
# the draw for whether a contact is named is fixed per contact.
struct _OffspringContacts{W, I}
    windows::W
    interventions::I
    limited::Bool
end

function _offspring_contacts(windows, interventions)
    return _OffspringContacts(windows, interventions, any(_limits_tracing, windows))
end

function (c::_OffspringContacts)(id, state)
    ind = individuals(state)[id]
    c.limited || return ind.secondary_case_ids
    T = typeof(ind.infection_time)
    named = Tuple{Int, T}[]
    for cid in ind.secondary_case_ids
        contact = individuals(state)[cid]
        route = get(contact.state, :_window, 0)
        route == 0 && (push!(named, (cid, T(-Inf))); continue)
        w = c.windows[route]
        t = T(-Inf)
        if w.contacts_from !== :infection
            t = T(get(ind.state, _resolved_key(w.contacts_from), Inf))
            isfinite(t) &&
                window_close(ind, _offspring_window(w), c.interventions) > t || continue
        end
        get(contact.state, :_named, true) || continue
        push!(named, (cid, t))
    end
    return named
end

# Whether every window can draw `ind`'s contacts before it settles. A ring grows
# past a person once, so drawing only some windows early would leave the rest,
# drawn at settlement, out of its reach.
function _draws_early(rts, ind)
    for (_, o) in rts
        _draws_before_settling(o.window) || return false
        isfinite(_window_open_time(ind, o.window)) || return false
    end
    return true
end

# Draw a person's contacts on this window, once it opens, unless the person is
# at the generation bound. Their places form a contiguous range; contact
# times stay in the draw records. Create the contacts as people when `born`.
function _draw_contacts!(o::_Offspring, race, ind, max_generation, born::Bool)
    first_place = length(o.tree) + 1
    ind.generation >= max_generation && return first_place:(first_place - 1)
    from_t = _window_open_time(ind, o.window)
    isfinite(from_t) || return first_place:(first_place - 1)
    (; state) = race
    o.draw_start = first_place
    counts = draw_offspring(
        stream(state.rng, ind.id, :offspring), o.window.offspring, ind, state
    )
    kernel = _window_kernel(counts, o.window.kernel, ind)
    kernel = _calendar_scaled_kernel(kernel, o.window.calendar, from_t)
    _draw_counts!(o, race, ind, counts, from_t, kernel, born)
    return first_place:length(o.tree)
end

# The kernel to draw each contact's time from: none for a case with no
# contacts to time, and none either for `OffspringTimes`, whose times are
# already given, so `o.window.kernel` goes unread and uncalled for it.
_window_kernel(counts, window_kernel, ind) =
    _has_contacts(counts) ? get_generation_time(window_kernel, ind) : NoGenerationTime()
_window_kernel(::OffspringTimes, window_kernel, ind) = NoGenerationTime()

# A window's own `calendar`, scaling its kernel's hazard by the schedule's
# value from `from_t` onwards, exactly as a `PairKernel`'s calendar does.
# Nothing to scale with no calendar, with no kernel to draw from
# (`NoGenerationTime()`), or with contact times `OffspringTimes` already gave
# (discarded by `_draw_counts!` for those, so left alone here too).
_calendar_scaled_kernel(kernel, calendar, from_t) =
    calendar === nothing ? kernel : _offspring_calendar_scaled(kernel, calendar, from_t)
_offspring_calendar_scaled(kernel::NoGenerationTime, calendar, from_t) = kernel
_offspring_calendar_scaled(kernel::Distribution, calendar, from_t) =
    _CalendarScaledKernel(kernel, calendar, from_t)

# Single-type: one count. Multi-type: a count per type.
function _draw_counts!(o::_Offspring, race, ind, n::Int, from_t, kernel, born)
    for _ in 1:n
        _draw_contact!(o, race, ind, from_t, kernel, 0, born)
    end
    return nothing
end
function _draw_counts!(
        o::_Offspring, race, ind, counts::Vector{Int}, from_t, kernel, born
    )
    for (type_idx, n) in enumerate(counts), _ in 1:n
        _draw_contact!(o, race, ind, from_t, kernel, type_idx, born)
    end
    return nothing
end
# `OffspringTimes`: each contact's offset from `from_t` is already known, so
# it stands in for `kernel` in `_draw_contact!`, wrapped as a `_FixedOffset`
# for `_window_infection_time` to resolve to a time with no draw, without
# also matching a kernel that mistakenly returns a bare number. `kernel`
# itself (always `NoGenerationTime` here, from `_window_kernel`) is unused.
# `OffspringTimes` lacks a per-type label, so a multi-type model has no type
# to give each contact; rather than collapse them all to type 1, this
# refuses to guess.
function _draw_counts!(
        o::_Offspring, race, ind, times::OffspringTimes, from_t, kernel, born
    )
    o.n_types > 1 && throw(
        ArgumentError(
            "an offspring function returned OffspringTimes for a multi-type model " *
                "(n_types = $(o.n_types)); OffspringTimes has no per-type label, so " *
                "it only works with n_types = 1. Return a per-type Vector{Int} of " *
                "counts instead."
        )
    )
    for Δt in times.times
        _draw_contact!(o, race, ind, from_t, _FixedOffset(Δt), 0, born)
    end
    return nothing
end

# The contact offsets of each type, for `state_from_cases` to give a multi-type
# window the later contacts it conditioned on, whose times are already known.
struct _TypedOffsets{T <: Real}
    times::Vector{Vector{T}}
end
_window_kernel(::_TypedOffsets, window_kernel, ind) = NoGenerationTime()
function _draw_counts!(
        o::_Offspring, race, ind, offsets::_TypedOffsets, from_t, kernel, born
    )
    for (type_idx, times) in enumerate(offsets.times), Δt in times
        _draw_contact!(o, race, ind, from_t, _FixedOffset(Δt), type_idx, born)
    end
    return nothing
end

# A window timed from a later state, such as onset, can draw a time before the
# case's own infection. No exposure happens then, so the draw gets no place.
function _draw_contact!(o::_Offspring, race, ind, from_t, kernel, type_idx, born)
    rng = stream(race.state.rng, ind.id, (:generation_time, o.route))
    t = _window_infection_time(kernel, from_t, rng)
    t < ind.infection_time && return nothing
    k = _place!(o.tree, race, ind, t, type_idx, o.route, length(o.tree) + 2 - o.draw_start)
    born && _birth!(o.tree, race, k)
    return nothing
end

# Propose the contacts the case drew on this window, those that fall before it
# closes. One that falls later is a contact who was never infected, and is
# created as one now; its draw stays on the tree rather than being released
# straight away, so `_finish!` can still read the time it was really exposed
# at back from it once the race's true end is known.
function _propose_along!(
        o::_Offspring, race, infector_id, opening_id, open_t, close_t, traits, live, ri
    )
    infector = race.state.individuals[infector_id]
    for k in o.pending
        o.tree.slots[k] == 0 && continue  # dropped when tracing reached it
        t = o.tree.drawn[abs(o.tree.slots[k])].time
        if t < close_t || t == close_t == Inf
            _propose!(race, k, opening_id, t)
        else
            _birth!(o.tree, race, k)
            _drop_if_prevented!(o, race, infector, k) || (o.tree.excluded[k] = true)
        end
    end
    o.pending = 1:0
    return nothing
end

# A run cut off at `stop_t` by a stopping rule or a time limit leaves contacts
# whose infection was still to be decided: those queued, and those drawn early
# for a ring member who had not settled. Their exposure falls after the run
# ended, as does that of a contact drawn after its infector's window closed but
# timed after `stop_t`, so none is part of the outbreak the run describes. One
# that tracing or an intervention already reached stays a contact of its case,
# with what was done to it, but with no infection time, as a network leaves a
# member the run never reached; the others were never created. Routes share
# the places, so the first route to finish does this for all of them.
#
# This marking is redone at every cut, including one the race is kept to
# continue; a returned state always reads as though it were finished for
# good. A still-undecided place keeps its draw and is marked regardless of
# `stop_t`; popping its queued event again restores its real time before the
# next cut's mark can be made (see `_birth!`). An excluded place is already
# decided, and is marked only once its own drawn time falls past `stop_t`;
# that time is read back from the draw first if an earlier, smaller cut left
# a `NaN` on it, so the comparison lands against the time it was really
# drawn for rather than that `NaN`. Both kinds of draw are released once the
# race's true end is known: an undecided one only if the race reached
# extinction, because a continuation still has it to decide; an excluded one
# is already decided and is released regardless.
function _finish!(o::_Offspring, race, stop_t, extinct, cut_by_max_time)
    kept = !extinct && cut_by_max_time
    (; state) = race
    for k in eachindex(o.tree.slots)
        slot = o.tree.slots[k]
        excluded = o.tree.excluded[k]
        undecided = slot != 0 && !excluded
        undecided && extinct && _release_draw!(o.tree, k)
        id = o.tree.ids[k]
        id == 0 && continue
        contact = individuals(state)[id]
        # An index case the run stopped before reaching stays an index case.
        contact.parent_id == 0 && continue
        # A contact that never happened has no exposure time to mark undecided.
        _is_withdrawn(contact) && continue
        # A shared tree has already had this place's draw released by an
        # earlier window's turn at `_finish!`; nothing more to restore then.
        if excluded && slot != 0
            isnan(contact.infection_time) &&
                (contact.infection_time = o.tree.drawn[abs(slot)].time)
            kept || _release_draw!(o.tree, k)
        end
        (undecided || contact.infection_time > stop_t) &&
            (contact.infection_time = oftype(contact.infection_time, NaN))
    end
    # An abort recorded on a contact before its infection was decided stands
    # only on one that was infected before it.
    isempty(race.interventions) && return nothing
    for id in o.tree.ids
        id == 0 || _drop_stale_abort!(individuals(state)[id])
    end
    return nothing
end

supplies_contacts(::BranchingProcess) = true

"""
    simulate_once(model::BranchingProcess, sim_opts; interventions, attributes,
                  progression, observation, recorder, rng)

Simulate a branching process on the continuous-time race. Each case creates its
contacts when it settles, one route per [`Infectiousness`](@ref) window, and
the race decides every contact in order of infection time.
"""
function simulate_once(
        model::BranchingProcess, sim_opts::SimOpts;
        interventions, attributes, progression, observation, recorder, rng
    )
    # An empty tuple lets the race omit intervention setup and per-case hooks.
    return _simulate_offspring(
        model, model.infectiousness, sim_opts,
        isempty(interventions) ? () : interventions;
        attributes, progression, observation, recorder, rng
    )
end

# A model of its own that says how many contacts each case makes, through
# `generate_offspring`, is a branching process with one window: the count is
# its offspring and `model_generation_time` its kernel, so it runs on the same
# route. Whether a tracing ring may draw a person's count before they settle is
# the model's own answer to `reads_settled_state`.
function generate_offspring(model::TransmissionModel, parent, state)
    throw(
        ArgumentError(
            "$(typeof(model)) defines neither `generate_offspring` nor `contacts_of`; " *
                "define one to say who each case infects."
        )
    )
end

struct _Generated{M <: TransmissionModel}
    model::M
end
(g::_Generated)(rng, ind, state) = generate_offspring(g.model, ind, state)
reads_settled_state(g::_Generated) = reads_settled_state(g.model)

function _simulate_generated(
        model::TransmissionModel, sim_opts::SimOpts;
        interventions, attributes, progression, observation, recorder, rng
    )
    window = Infectiousness(_Generated(model); kernel = model_generation_time(model))
    return _simulate_offspring(
        model, (window,), sim_opts, isempty(interventions) ? () : interventions;
        attributes, progression, observation, recorder, rng
    )
end

function _simulate_offspring(
        model::TransmissionModel, windows, sim_opts::SimOpts, interventions;
        attributes, progression, observation, recorder, rng
    )
    state = initialise_state(model, sim_opts, interventions, progression, attributes, rng)
    # The race counts the index cases as it settles them.
    state.cumulative_cases = 0
    fill!(state.group_cases, 0)
    interventions = _take_mass_campaigns!(state, interventions)
    T = _timetype(state)
    tree = _take_tree(
        T, length(individuals(state)), map(w -> w.until, windows),
        map(_limits_tracing, windows), map(w -> Float64(w.traceable), windows)
    )
    routes = ntuple(
        i -> RaceRoute(
            _offspring_window(windows[i]), _Offspring(windows[i], i, tree, n_types(model))
        ),
        length(windows)
    )
    sellke_race!(
        state, tree, rng, sim_opts;
        seeding = RaceSeeding(
            (best, _, _) -> begin
                fill!(best, zero(T))
                for k in (sim_opts.n_initial + 1):length(best)
                    best[k] = individuals(state)[k].infection_time
                end
                best
            end;
            introduced = _find_introduction(IntroducedCases, model)
        ),
        routes, interventions, contacts = _offspring_contacts(windows, interventions),
        risks = transmission_risks(model), recorder
    )
    # A race cut off rather than reaching extinction keeps `tree` as its
    # continuation's `members` (see `_RaceContinuation`); returning it to the
    # pool here would hand the very same, still-referenced tree to an
    # unrelated race.
    state.continuation === nothing && _return_pooled!(tree)
    apply_observation!(observation, state, rng)
    return state
end

# When a window opens for a case. A window measured from onset opens at the time
# onset would have happened, so infectiousness that follows a shared course
# relative to onset also applies to a case that never has symptoms.
function _window_open_time(ind, window)
    window.from_key === :onset_time && return _potential_onset_time(ind)
    return _state_time(ind, window.from, window.from_key)
end
