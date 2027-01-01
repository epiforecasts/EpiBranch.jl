"""
    _sellke_race!(state, members, rng; kwargs...)

The race behind [`sellke_race!`](@ref EpiBranch.sellke_race!), which documents
its keywords. It does not resolve `max_time`, `max_generation` or
`stopping_rules` from the simulation options, nor reconcile the state's
aggregate bookkeeping.
"""
function _sellke_race!(
        state::SimulationState, members::AbstractVector{Int},
        rng::AbstractRNG; interventions = (), kwargs...
    )
    # The interventions and the progression are converted to `Tuple`s once
    # here, and the race runs behind this call. The compiler then resolves
    # the hooks called for every case and every proposal. Everything else
    # that reads `state.transitions` and `interventions` still gets the
    # `Vector`s.
    return _sellke_race_typed!(
        state, members, rng, Tuple(interventions), Tuple(state.transitions);
        interventions, kwargs...
    )
end

# Trace forward from a settled case and back to its infector, then forward again
# from anyone a trace isolated or isolated earlier; those walks can move others
# in turn. Without a tracer there is nothing to collect, and building the list
# would allocate for every settled case. `contacts` is typed to specialise the
# call, because an unspecialised closure argument is heap-allocated on every call.
function _trace_case!(
        state, ind, interventions, contacts::C, pos, tracing, tracing_source
    ) where {C}
    (tracing || tracing_source) || return nothing
    moved = typeof(ind)[]
    traced = _trace_from!(state, ind, interventions, contacts, pos, tracing, moved)
    found = _trace_source!(state, ind, interventions, tracing_source)
    found === nothing || push!(moved, found)
    if !isempty(moved)
        while !isempty(moved)
            retraced = _trace_from!(
                state, popfirst!(moved), interventions, contacts, pos, tracing, moved
            )
            if retraced !== nothing
                traced = traced === nothing ? retraced : union!(traced, retraced)
            end
        end
        # Those walks can reach `ind` before it counts as settled.
        _each(interventions) do iv
            on_late_trace!(iv, ind, state)
            return nothing
        end
    end
    return traced
end

function _sellke_race_typed!(
        state::SimulationState, members::AbstractVector{Int},
        rng::AbstractRNG, typed_interventions::Tuple, typed_transitions::Tuple;
        seed! = nothing, targets = nothing,
        from::Union{Symbol, Nothing} = nothing, until::Union{Tuple, Nothing} = nothing,
        routes = nothing, interventions = (), contacts = nothing, risks = (),
        introduction = nothing, watches = nothing, projections = nothing,
        max_time = Inf, max_generation = typemax(Int), stopping_rules = (),
        recorder::ContactRecorder = NoContactRecorder(), resume = nothing,
        seeded = nothing, arrivals = (), introduced = nothing, transmission = nothing,
        retransmit = false, rebuild = true
    )
    # A model either passes `routes`, a collection of `(RouteWindow, targets)`
    # pairs, or the single-route shorthand `from`/`until`/`targets`. The
    # shorthand's one window opts into intervention removal, which is what a
    # model with no route structure of its own means by isolation. Passing both
    # is an error, because a routed model's windows would silently drop the
    # shorthand's censoring, including intervention removal.
    if routes === nothing
        targets === nothing && throw(
            ArgumentError(
                "_sellke_race! needs either `routes` or the `targets` shorthand"
            )
        )
        rts = ((shorthand_window(from, until), targets),)
    else
        (targets === nothing && from === nothing && until === nothing) ||
            throw(
            ArgumentError(
                "_sellke_race! takes either `routes` or `from`/`until`/`targets`, " *
                    "not both; list the censoring states in each route's `until`"
            )
        )
        rts = routes
    end
    resume === nothing && seed! === nothing && throw(
        ArgumentError("_sellke_race! needs `seed!` unless it is resuming a cut race")
    )
    m = length(members)
    # Candidate times share the state's timing type (a dual under automatic
    # differentiation), so a gradient with respect to a transmission parameter
    # flows through the contact draws into the infection times.
    T = _timetype(state)
    # Resuming a cut race reuses the buffers it left its queue in, rather than
    # a fresh pool entry, so popping continues from exactly where it stopped.
    buffers = resume === nothing ? _take_buffers(T) : resume.buffers
    best = resume === nothing ? fill!(resize!(buffers.best, m), T(Inf)) : buffers.best
    processed = resume === nothing ? fill!(resize!(buffers.processed, m), false) :
        buffers.processed
    pos = _member_positions(members)
    # A route an intervention does not apply to, by `risk_applies`, is neither
    # cut by that intervention's removal nor blocked by the per-contact risks
    # that stand in for one: a household route runs on through an isolation
    # scoped away from it, and blocking every proposal it makes would cut it
    # just as surely. This also lets several interventions share a window
    # removed by interventions while each still only closes the
    # routes it names, as an `OnRoutes`-wrapped one does. A vaccine's
    # protection is no removal, and a vaccinated person is protected at home
    # too, so risks scoped to every route still apply. The model's own risks
    # and the per-individual multipliers always apply, since they belong to
    # the people and the edge.
    introduction_interventions = filter(iv -> risk_applies(iv, nothing), interventions)
    route_interventions = [
        filter(iv -> risk_applies(iv, w), interventions)
            for (w, _) in rts
    ]
    route_applies = [Bool[risk_applies(iv, w) for iv in typed_interventions] for (w, _) in rts]
    close_keys = map(
        ((w, _),) -> Symbol[_time_keys(w.window.until)...], rts
    )
    removable = map(((w, _),) -> removed_by_interventions(w), rts)

    # The host state each route's kernel reads, as the keys it declares through
    # `watched_records`. A route that declares nothing draws from hazards fixed
    # for the run, so its contacts are never redrawn; the race watches the union
    # of the keys the live routes declare, and a key belongs to the routes that
    # declared it, which is how a record that moves reaches only the pairs whose
    # own kernel reads it.
    (;
        watch, snapshot, watched_keys, key_routes, route_projections,
        full_snapshot, live_route, live,
    ) = _race_watch(state, members, rts, watches, projections)
    route_names = Tuple(w.name for (w, _) in rts)

    # A popped entry is final unless the risks block it: every other pending
    # proposal is at a later time, a blocked pair's next contact is later again,
    # and a proposal still to be made opens no earlier than the infection time of
    # a case that has not settled. So the risks are resolved on the pop rather
    # than when the infector settled, against the state as it stands at the
    # candidate time — which is what a contact traced, and dosed, in between
    # depends on.
    #
    # A member whose earliest contact is blocked falls back on its other
    # proposals, so when something can block, every proposal is kept: `proposals`
    # says which opening each was made from, when its next contact falls, and
    # which proposal to the same member comes next in the list `head` starts.
    # Only the member's earliest is in the heap, named by `represents`, and when
    # a contact is blocked the next earliest takes its place.
    #
    # Nothing can block unless the model or an intervention says so — the two
    # per-individual traits are in the draw, not here — and then no member ever
    # falls back, so the lists are not built at all and a heap entry names its
    # opening directly.
    # Whether any per-individual trait is set. Both are constants of the two
    # people, so a race where none is set can leave the target's record alone
    # when it draws — a saving worth having on a dense graph, where that record
    # is a pointer chase per proposal, and on a lazily populated model, where
    # reading it would otherwise realise a node merely proposed a contact (see
    # `EpiBranch.lazily_populate!`). Susceptibility and infectiousness are set
    # only by `state.attributes`, never by an intervention (one changes
    # transmission through the risks it declares instead), so whether either
    # can depart from 1 is a static fact about the model, not the population:
    # `offspring_law_unchanged` already answers `false` for exactly the
    # attributes that can set them away from their neutral value.
    traits = !offspring_law_unchanged(state.attributes)
    # A settled member only ever becomes a target again by going through the
    # same blocked-contact redraw every other risk uses (see `reinfects`
    # below), which needs every proposal kept rather than just each member's
    # earliest. Only members that can be reached more than once can be
    # reinfected: a contact created as it is proposed has a single infector.
    reinfects = _proposal_fallback(members) && _allows_reinfection(state)
    # Lists retain alternatives after a block. A live kernel can redraw a
    # contact, and an introduction can recur even for single-exposure members.
    # A route that checks its own built-in risks (`_route_may_block`) can block
    # a member that another case may still reach.
    blockers = live || reinfects || (
        (introduction !== nothing || _proposal_fallback(members)) && (
            !isempty(risks) || any(has_competing_risk, interventions)
        )
    ) || (_proposal_fallback(members) && any(((_, rt),) -> _route_may_block(rt), rts))
    # A route whose contacts the race checks against built-in risks of its own
    # (`_route_may_block`) checks every proposal too. Where its members cannot
    # fall back (`_Offspring`), it proposes each member once, so a blocked
    # contact has nothing to fall back on and needs no lists.
    checks = blockers || any(((_, rt),) -> _route_may_block(rt), rts)
    # A resumed race keeps the setting it was started with, because its
    # buffers were sized for it. One that kept no proposals to fall back on can
    # still take blocking interventions added on continuation where every route
    # can redraw its contacts from the pause (a listed route always can, a route
    # proposing its own contacts if it is a `resumable_route`). The lists are
    # then rebuilt from those redraws, at no cost to a run that never needs them.
    redraws = resume !== nothing && (retransmit || (blockers && !resume.may_block)) &&
        _proposal_fallback(members) &&
        all(((_, rt),) -> !proposes_own_contacts(rt) || resumable_route(rt), rts)
    may_block = resume === nothing ? blockers : (resume.may_block || redraws)
    resume !== nothing && retransmit && !redraws && throw(
        ArgumentError(
            "the model given at the continuation changes the transmission, but a " *
                "route of the paused race cannot redraw its pending contacts"
        )
    )
    resume !== nothing && blockers && !may_block && throw(
        ArgumentError(
            "a continuation call's `interventions`/`risks` can block contacts, " *
                "but the call that cut the race off kept no fallback proposals " *
                "to block against, and a route of this model cannot redraw its " *
                "contacts from the pause; continue a race with the same model " *
                "it was started with"
        )
    )
    # Whether each of the two `_open_routes!` passes below has a route to
    # open. A model with only one kind of route (every benchmarked model so
    # far) then skips the pass that would open none of them, rather than
    # walking every route only to find none match it.
    self_proposing = any(((_, rt),) -> proposes_own_contacts(rt), rts)
    listed_routes = any(((_, rt),) -> !proposes_own_contacts(rt), rts)
    tracing = any(traces_contacts, interventions)
    tracing_source = any(traces_source, interventions)
    # Whether `_apply_case_actions!` is worth calling on a model that
    # names no contacts: an intervention declaring `needs_contacts = false`
    # (`GroupVaccination`) still has candidates to offer it there.
    acting = filter(proposes_actions, interventions)
    # Those a person a route creates as it goes is offered on creation.
    creating = filter(iv -> !acts_on_population(iv) && !needs_contacts(iv), acting)
    contactless_actions = any(iv -> !needs_contacts(iv), acting)
    # A resumed race keeps every one of these exactly as its last pop left
    # them, rather than starting them fresh: that is its leftover queue.
    # Pulled out into its own function rather than left as an inline branch:
    # inlined, it measurably slowed every case the race settles, resumed or
    # not.
    openings, proposals, head, represents, queue =
        _race_queue_buffers(resume, buffers, may_block, m)
    if redraws && rebuild
        _reset_proposals!(
            queue, proposals, head, best, represents, processed, openings, resume.may_block
        )
    end
    # An admitted action's effect is deferred onto this same queue, as an
    # event naming no member (`0`, which no case position ever is) and
    # indexing `pending_actions` instead of a proposal. `_apply_case_actions!`
    # installs this sink in `state.scratch` for the span of its own call, the
    # only place `acting` is ever offered a case to act on; a dose given
    # upfront to the whole population, or to a contact as it is created,
    # therefore still runs the moment it is admitted. An action timed in a
    # type other than the race's own, such as a dose delay differentiated by
    # a parameter the race's own candidate times do not include, cannot
    # share this queue and runs there and then instead. A `claim!`-only
    # effect, such as a dose's, never needed deferring in the first place,
    # so this restriction never touches it.
    pending_actions = resume === nothing ? empty!(buffers.pending_actions) :
        buffers.pending_actions
    action_sink = (action, admitter) -> begin
        if action.time isa T
            push!(pending_actions, (_DeferredAction(action), admitter))
            _enqueue!(queue, _Event(action.time, 0, length(pending_actions)))
        else
            _fire_action!(admitter, state, action)
        end
        return nothing
    end

    # Set up interventions added on continuation on the existing people.
    if resume !== nothing
        added = Tuple(filter(iv -> !(iv in resume.interventions), interventions))
        if !isempty(added)
            for ind in individuals(state)
                (state.lazy !== nothing && ind === state.lazy.placeholder) && continue
                _initialise!(added, ind, state)
            end
            lazy = state.lazy
            lazy === nothing || (
                state.lazy = _LazyPopulation(
                    lazy.placeholder, (lazy.interventions..., added...), lazy.setup
                )
            )
            _apply_population_actions!(
                state, added, _population_members(members), action_sink
            )
        end
    end
    # An intervention declaring `acts_on_population` needs no case settled to
    # propose its actions, so it is offered every member before the race
    # starts rather than case by case as the race goes; a resumed race already
    # did this on its first call. It runs after the setup of the queue, which
    # the offers of a budgeted campaign use.
    if resume === nothing
        _apply_population_actions!(
            state, interventions, _population_members(members), action_sink
        )
        seed!(best, members, rng)
    end
    # The seeds' own opening: no infector, so nothing about it is ever read.
    resume === nothing && push!(openings, _RouteOpening(0, 0, zero(T), T(Inf)))
    # The chosen initial cases' opening, which the risk check skips: they are
    # infected at the seed whatever the risks.
    if resume === nothing && seeded !== nothing
        push!(openings, _RouteOpening(0, _SEEDED_ROUTE, zero(T), T(Inf)))
        # Like the seeds' own opening, it is never watched, but it takes the
        # slot its position in `openings` implies.
        live && _watch_opening!(watch, 0, false)
    end
    due = introduced !== nothing && _arrivals_due(introduced, max_time)
    if resume === nothing && (!isempty(arrivals) || (due && _queues_arrivals(members)))
        push!(openings, _RouteOpening(0, _ARRIVAL_ROUTE, zero(T), T(Inf)))
        live && _watch_opening!(watch, 0, false)
    end
    seeded_ids = seeded === nothing ? nothing : Set{Int}(seeded)
    # Proposals a redraw has unlinked, which stay in `proposals` and the heap
    # until they are compacted away.
    orphans = 0
    # The clock of the last pop, each pop at it as how many openings existed
    # then and the member position popped, and the largest such position. The
    # heap orders ties by position, so a pop at `clock` resolves every contact
    # at `clock` to that position or below from the openings existing then.
    clock = T(-Inf)
    pops = Tuple{Int, Int}[]
    passed = 0
    # Whether `max_generation` has suppressed a case's own transmission, so
    # the run finishing with no candidates left is reported as cut off rather
    # than as having reached extinction on its own. A resumed race inherits
    # this from the run it continues.
    capped_generation = resume === nothing ? false : resume.capped_generation
    # What a route needs to propose from an opening (see `_propose_along!`).
    # Every field is bound once and only mutated in place.
    race = (;
        queue, proposals, head, best, represents, processed, pos, state, rng, members,
        openings, watch, snapshot, watched_keys, may_block, max_time, reinfects,
        route_projections, full_snapshot, interventions = typed_interventions,
        creating, buffers, transmission,
    )
    # What tracing and the interventions' actions read as a case's contacts. A
    # route that creates contacts as it goes creates a ring member's when the
    # ring reaches it.
    case_contacts = _case_contacts(contacts, rts, race, max_generation)
    if resume === nothing
        for t in arrivals
            _enqueue!(queue, _Event(T(t), 0, -1))
        end
        for k in 1:m
            best[k] < Inf || continue
            seeded_time = best[k]
            best[k] = T(Inf)
            _propose!(
                race, k, seeded_ids !== nothing && members[k] in seeded_ids ? 2 : 1,
                seeded_time
            )
        end
    else
        # A route that samples its own contacts rather than listing them
        # (`MassAction`) only drew them up to the race's own time limit where
        # its window never closes, and remembered which group pairs it cut
        # short (see `propose_along`'s `capped`). Resuming redraws exactly
        # those, from the limit the previous call stopped at: the exponential
        # kernel behind mass action is memoryless, so that redraw over the
        # extended window is the same draw as sampling the whole window at
        # once would have been.
        for (ri, (_, route_targets)) in enumerate(rts)
            if redraws
                _redraw_route!(route_targets, race, ri, resume.max_time, traits)
            else
                resume_route!(route_targets, race, ri, resume.max_time, traits)
            end
        end
        if introduced !== nothing
            _resume_arrivals!(
                members, race, rts,
                _arrival_times(introduced, resume.max_time, max_time, rng), live
            )
        end
    end

    while !isempty(queue)
        event = _dequeue!(queue)
        bt, j, p = event.time, event.member, event.ref
        # Pops come in increasing time, so every later infection also falls
        # after `max_time`: those individuals stay uninfected, and the race
        # was cut off rather than reaching extinction on its own. The pop
        # above took this event out of the queue to read its time; put it
        # back before leaving, so a continuation (`simulate`'s continuation
        # method) pops the very same event first rather than losing it.
        if bt > max_time
            _enqueue!(queue, event)
            return _finish_race!(
                rts, race, false, max_time, capped_generation, true,
                contacts, introduction, watches, projections, max_generation, stopping_rules,
                introduced
            )
        end
        # A deferred action's own event: no member settles from it, so it
        # skips the pop bookkeeping below, which is about resolving a case.
        # Running it may admit further actions of its own (an effect's
        # return); those belong on this same queue too, so the sink is
        # reinstalled for the span of executing it.
        if j == 0 && p < 0
            _arrive!(race, bt)
            continue
        end
        if j == 0
            action, admitter = pending_actions[p]
            _with_action_sink(state, action_sink) do
                _fire_action!(admitter, state, action)
            end
            live && (
                orphans = _redraw_if_moved!(
                    orphans, 0, bt, queue, proposals, head, best, represents,
                    snapshot, watched_keys, key_routes, state, members, watch,
                    openings, processed, full_snapshot, route_projections,
                    route_names, pos, rts, pops, passed, rng, reinfects
                )
            )
            continue
        end
        # Only a redraw of a live kernel reads which pops happened at this clock.
        if live
            if bt != clock
                clock = bt
                empty!(pops)
                passed = 0
            end
            push!(pops, (length(openings), j))
            passed = max(passed, j)
        end
        may_block && (proposals[p] = _dequeue(proposals[p]))
        _stale_proposal(members, processed, represents, j, p) && continue
        opening = _event_opening(members, event, openings, proposals, may_block)
        infector_id = opening.infector

        ind = _member!(members, race, j)
        # Set once the progression can reach `:susceptible_again`: `ind` has
        # already settled an earlier episode, so this candidate is a
        # reinfection if `HostImmunity` lets it through below, rather than a
        # first infection. `_proposal_blocked` resolves a risk against `ind`
        # as the candidate it is testing, leaving `ind.infection_time` at `bt`
        # once it decides not to block; the prior episode's own time is saved
        # here so it survives that to reach `InfectionEpisode` below.
        reinfection = processed[j]
        prior_infection_time = reinfection ? ind.infection_time : zero(T)
        # A seeded time is a community introduction when the model gave the race
        # an `introduction`, and an index case otherwise. An introduction is put
        # to the risks that act on the person introduced (susceptibility, a
        # vaccine's protection, the model's own) but not to isolation or
        # quarantine, which stand in for removing an infector that is outside
        # the population here. The person stands in for the infector those
        # risks read. A risk of your own that reads the infector should
        # therefore return nothing when the two are the same individual. An
        # index case is put to no risk at all.
        source = infector_id == 0 ? ind : individuals(state)[infector_id]
        is_seeded = opening.route == _SEEDED_ROUTE
        if infector_id == 0 && !reinfection && get(ind.state, :infection_route, nothing) === :arrival &&
                susceptible_fraction(state, ind) <= 0
            _discard_proposal!(members, best, j)
            continue
        end
        if checks && !is_seeded && (infector_id != 0 || introduction !== nothing)
            blocked, prevented, permanent, certain_release = _proposal_blocked(
                state, source, ind, bt, risks,
                opening.route <= 0 ? introduction_interventions :
                    route_interventions[opening.route],
                opening.route <= 0 ? _sellke_builtin_risk_blocks :
                    _on_route((_, rt) -> _route_builtin_blocks(rt), rts, opening.route)
            )
            if blocked
                # The contact did not transmit. The pair goes on meeting unless
                # the block is `permanent`; `recorder` sees every blocked
                # proposal, and a permanent one keeps drawing only if it says
                # the pair's draws still matter (see the `_sellke_race!`
                # docstring).
                # A block that stops the meeting leaves no contact to record, to
                # keep drawing for or to list on the infector.
                prevented && opening.route > 0 && _on_route(
                    (_, rt) -> _withdraw_contact!(rt, race, source, ind), rts, opening.route
                )
                keeps_drawing = !prevented && _logs_blocked(members, source, ind) &&
                    records_contacts(recorder, source, ind, state, bt)
                if !blockers
                    _discard_proposal!(members, best, j)
                    continue
                end
                if permanent && !keeps_drawing
                    proposals[p] = _at(proposals[p], T(Inf))
                else
                    if opening.route <= 0
                        source_ext, close_t = introduction
                        kernel = community_introduction_law(source_ext, members[j], ind)
                        open_t = zero(T)
                        mult = ind.susceptibility
                    else
                        # Which route's targets to ask is known only at run time,
                        # so the routes are walked rather than indexed: indexing a
                        # tuple of routes with a running value would put the whole
                        # tuple on the heap, once per race.
                        kernel = _route_pair_kernel(
                            rts, opening.route, infector_id,
                            members[j], state
                        )
                        open_t = opening.open_t
                        close_t = opening.close_t
                        mult = source.infectiousness * ind.susceptibility
                    end
                    nxt = open_t + _next_contact(
                        stream(rng, (infector_id, members[j]), (:contact, opening.route)),
                        kernel, mult, bt - open_t, close_t - open_t,
                        certain_release === nothing ? nothing :
                            certain_release - open_t
                    )
                    proposals[p] = _at(proposals[p], nxt < close_t ? nxt : T(Inf))
                end
                _requeue!(queue, proposals, head, best, represents, j)
                continue
            end
        end
        processed[j] = true
        _settled_proposal!(members, j)
        if reinfects
            # Anyone else still meeting `ind` — a household-mate whose own
            # proposal to them lost this race — gets a chance to redraw
            # towards `ind`'s next `susceptible_again_time` rather than being
            # abandoned: the entry this candidate used is retired, and the
            # chain's next earliest, if any, takes its place in the heap.
            proposals[p] = _at(proposals[p], T(Inf))
            _requeue!(queue, proposals, head, best, represents, j)
            # The community hazard made its one introduction attempt at the
            # seed, before anyone was settled; a settled member needs a fresh
            # one armed for them, on the same memoryless schedule, to be
            # reachable again after this episode.
            if introduction !== nothing
                source_ext, close_t = introduction
                kernel = community_introduction_law(source_ext, members[j], ind)
                nxt = _next_contact(rng, kernel, ind.susceptibility, bt, close_t)
                nxt < close_t &&
                    _propose!(queue, proposals, head, best, represents, j, 1, nxt, true)
            end
        end
        if reinfection
            ind.infection_time = prior_infection_time
            close_episode!(ind, InfectionEpisode(ind))
            # `ind` is the case being processed again, so `is_settled` must
            # go back to false until this new episode's own call to
            # `_apply_case_actions!` below marks it settled afresh.
            ind.state[:_settled] = false
        end

        ind.infection_time = bt
        ind.state[:infected] = true
        ind.state[:index] = infector_id == 0
        if infector_id != 0
            infector = individuals(state)[infector_id]
            ind.parent_id = infector.id
            ind.generation = infector.generation + 1
            ind.chain_id = infector.chain_id
            # This pair may have been logged earlier from a non-permanent
            # block that `recorder` was asked to keep drawing; it infected
            # after all, so that logged exposure is retracted.
            _retract_contact!(recorder, infector, ind, state)
            # Only a model with named routes reports one. The single-window
            # shorthand has one window covering the whole model, so its name
            # identifies the model, where `:infection_route` is meant to
            # identify the setting a case was infected in.
            _on_route(
                (w, rt) -> _record_infection!(rt, infector, ind, w, routes !== nothing),
                rts, opening.route
            )
        elseif is_seeded
            ind.state[:seeded] = true
        elseif opening.route == _ARRIVAL_ROUTE
            ind.state[:infection_route] = :arrival
        elseif introduction !== nothing
            ind.state[:infection_route] = :external
        end
        # The infection time is now fixed, so an intervention whose effect
        # depends on the exposure the race chose can settle it (see
        # `on_infection_settled!`), before the onset derived from it or any
        # transition reads it.
        _each(typed_interventions) do iv
            on_infection_settled!(iv, ind, state, rng)
            return nothing
        end
        # A pre-created node has no infection time, and so no onset, until now.
        # Derive the onset from the infection time before transitions and
        # interventions, such as onset-triggered isolation, read it.
        _set_onset_from_incubation!(ind)
        # Cases are popped in increasing infection time: this case's infection
        # time is the clock, and it is the next case in sequence, unless it is
        # a reinfection of someone already counted: `cumulative_cases` counts
        # people, not episodes, as the post-loop reconcile
        # (`_reconcile_sellke_bookkeeping!`) does, so a reinfection leaves the
        # count unchanged.
        _settle_case!(
            state, ind, typed_interventions, typed_transitions,
            reinfection ? state.cumulative_cases : state.cumulative_cases + 1
        )
        # `_settle_case!` has just brought `state.cumulative_cases`,
        # `max_infection_time` and `current_generation` up to this case, which
        # is what a rule not already captured by `max_time`/`max_generation`
        # reads; ending here rather than after this case transmits matches
        # `MaxCases` stopping at the first `n` infections in time.
        _any_stop(stopping_rules, state) &&
            return _finish_race!(
            rts, race, false, bt, capped_generation, false,
            contacts, introduction, watches, projections, max_generation, stopping_rules,
            introduced
        )
        # A route that creates its contacts as it goes creates this case's now,
        # so that tracing and the interventions' actions can reach them.
        # Unrolled over `rts` rather than looped over (see `_mint_all!`), for
        # the reason given there.
        _mint_all!(rts, race, ind, max_generation)
        # `state.attributes` is not the only way a person's susceptibility or
        # infectiousness can leave its neutral value of 1: an intervention's
        # own `resolve_individual!`/`on_infection_settled!` can set either
        # field directly too (`transmission_traits`'s own docstring
        # recommends exactly this for rules it doesn't cover). `ind` has
        # just resolved its own, so folding it in here, rather than scanning
        # every member for it upfront, catches the change before this case's
        # own contacts are proposed below, at the cost of one comparison per
        # settled case rather than one per member of the population.
        traits |= ind.susceptibility != 1 || ind.infectiousness != 1
        # A route that proposes its own contacts (`proposes_own_contacts`) has
        # nothing for tracing to read until it opens. It therefore opens here,
        # before tracing, rather than with the rest below, so tracing reads
        # back the same proposals this case's own transmission will use. Such
        # a route never watches host records (`_propose_along!` refuses a live
        # one), so opening it ahead of this case's own actions does not take
        # from the later routes below anything they still need from those
        # records. A model with no such route (`self_proposing`, computed
        # once above) skips this pass outright, rather than walking every
        # route only to find none of them match it.
        open_ctx = (;
            race, ind, members, openings, j, max_generation, close_keys,
            removable, watch, live, live_route, route_projections,
            full_snapshot, traits, interventions = typed_interventions, route_applies,
        )
        self_proposing && (
            capped_generation = _open_routes!(rts, open_ctx, capped_generation, true)
        )
        # `traced` is assigned once because the closure below captures it, and
        # reassigning a captured variable boxes it on every settled case.
        traced = _trace_case!(
            state, ind, typed_interventions, case_contacts, pos, tracing, tracing_source
        )
        # A model with nothing in `acting` never calls `admit_actions!`
        # inside `_apply_case_actions!`. Installing the sink anyway, a
        # `Dict{Any, Any}` write and delete per settled case, would cost
        # every case for a feature it never uses.
        if contacts !== nothing || contactless_actions
            if isempty(acting)
                _apply_case_actions!(
                    state, ind, acting, members, processed, case_contacts, pos, traced
                )
            else
                _with_action_sink(state, action_sink) do
                    _apply_case_actions!(
                        state, ind, acting, members, processed, case_contacts, pos, traced
                    )
                end
            end
        end

        # Only a live kernel whose host records actually moved needs its pending
        # contacts redrawn. Resolving a case usually leaves every record alone —
        # a policy applies to one case out of hundreds — and then the contacts
        # already drawn still come from the hazards in force, so the race takes
        # the ordinary path. Either way this case's own openings are drawn
        # inline below, from the records as they now stand.
        live && (
            orphans = _redraw_if_moved!(
                orphans, j, bt, queue, proposals, head, best, represents,
                snapshot, watched_keys, key_routes, state, members, watch,
                openings, processed, full_snapshot, route_projections,
                route_names, pos, rts, pops, passed, rng, reinfects
            )
        )

        # Each route opens and closes on its own states, so a case can still be
        # transmitting on one while another has been cut. A route whose `from`
        # state was never reached contributes nothing, which is how a survivor
        # never materialises funeral contacts. Unrolled over `rts` rather than
        # looped over (see `_open_routes!`), for the reason given there. Skipped
        # when every route proposes its own contacts (`listed_routes`), for the
        # reason given above the early pass.
        listed_routes && (
            capped_generation = _open_routes!(rts, open_ctx, capped_generation, false)
        )
    end
    return _finish_race!(
        rts, race,
        !capped_generation && !due &&
            !any(((_, route_targets),) -> _pending_beyond(route_targets, race), rts),
        race.max_time, capped_generation, !capped_generation,
        contacts, introduction, watches, projections, max_generation, stopping_rules,
        introduced
    )
end

# Let each route tidy up what the race left undecided when it ended at
# `stop_t`, then report whether the race reached extinction. Only a race cut
# off by `max_time` (or, short of that, mass action still owed a redraw past
# it) leaves a queue safe to pop further. That race alone keeps it on
# `state`, as a [`_RaceContinuation`](@ref), for [`simulate`](@ref)'s
# continuation method to resume. Extinction, a stopping rule, or
# `max_generation` has already let through everything up to its own cap, and
# popping on would let through more. Each of those clears the continuation
# and returns the buffers to the pool.
#
# `contacts`/`introduction`/`watches`/`projections`/`max_generation`/
# `stopping_rules` are only needed for the `_RaceContinuation` built below, so
# they are threaded through as plain arguments rather than stored on `race`
# itself: `race` is passed to every route and intervention hook in the race's
# hot loop, and keeping these fields on it there measurably slowed every one
# of those calls.
function _finish_race!(
        rts, race, extinct, stop_t, capped_generation, cut_by_max_time,
        contacts, introduction, watches, projections, max_generation, stopping_rules,
        introduced
    )
    for (_, route_targets) in rts
        _finish!(route_targets, race, stop_t, extinct, cut_by_max_time)
    end
    if extinct || !cut_by_max_time
        race.state.continuation = nothing
        _return_buffers!(race.buffers)
    else
        # A route reporting a pending window but no working `resume_route!`
        # would otherwise lose its leftover contacts without warning the
        # moment `simulate(model, state; max_time)` resumes this race.
        for (_, route_targets) in rts
            _pending_beyond(route_targets, race) && !resumable_route(route_targets) &&
                throw(
                ArgumentError(
                    "route `$(nameof(typeof(route_targets)))` reports pending_beyond " *
                        "but has no matching `resume_route!`, so the contacts its " *
                        "capped window still owes cannot be redrawn on resume; " *
                        "`simulate(model, state; max_time)` cannot continue this race"
                )
            )
        end
        # `stop_t` is `max_time` as the caller gave it, a plain `Float64`
        # even under automatic differentiation; converted to the state's own
        # timing type to match `race.buffers`, so the two share one type
        # parameter in `_RaceContinuation`.
        race.state.continuation = _RaceContinuation(
            rts, race.members, contacts, introduction, watches,
            projections, max_generation, stopping_rules,
            capped_generation, convert(_timetype(race.state), stop_t), race.buffers,
            race.may_block, cut_by_max_time, race.interventions, race.transmission,
            introduced
        )
    end
    return extinct
end
_finish!(route_targets, race, stop_t, extinct, cut_by_max_time) = nothing

_queues_arrivals(members) = true
function _resume_arrivals!(members, race, rts, times, live)
    T = eltype(race.best)
    if !isempty(times) && !any(o -> o.route == _ARRIVAL_ROUTE, race.openings)
        push!(race.openings, _RouteOpening(0, _ARRIVAL_ROUTE, zero(T), T(Inf)))
        live && _watch_opening!(race.watch, 0, false)
    end
    for t in times
        _enqueue!(race.queue, _Event(T(t), 0, -1))
    end
    return nothing
end

# A fresh race starts these empty (sized to `m`, or to nothing where
# `may_block` lets the race skip them); a resumed one keeps them exactly as
# its last pop left them, its leftover queue.
function _race_queue_buffers(resume, buffers, may_block, m)
    resume === nothing && return (
        empty!(buffers.openings), empty!(buffers.proposals),
        fill!(resize!(buffers.head, may_block ? m : 0), 0),
        fill!(resize!(buffers.represents, m), 0), empty!(buffers.queue),
    )
    return buffers.openings, buffers.proposals, buffers.head, buffers.represents, buffers.queue
end

# Start the proposal lists afresh for a resumed race. `represents` indexes
# `proposals` if the race kept lists (`lists`), else `openings`.
function _reset_proposals!(
        queue, proposals, head, best, represents, processed, openings, lists
    )
    T = eltype(best)
    actions = Any[]
    _each_event(event -> event.member == 0 && push!(actions, event), queue)
    empty!(queue)
    kept = Tuple{Int, Int, T}[]
    for k in eachindex(best)
        w = represents[k]
        (processed[k] || w == 0) && continue
        o = lists ? proposals[w].opening : w
        openings[o].infector != 0 && continue
        push!(kept, (k, o, best[k]))
    end
    empty!(proposals)
    resize!(head, length(best))
    fill!(head, 0)
    fill!(best, T(Inf))
    fill!(represents, 0)
    foreach(event -> _enqueue!(queue, event), actions)
    for (k, w, t) in kept
        _propose!(queue, proposals, head, best, represents, k, w, t, true)
    end
    return nothing
end

# Redraw every contact `route_targets` has still to propose after `old_max_time`,
# whatever the last call kept or discarded: the contacts of each case whose
# window reaches past it. A contact before it was settled. A route proposing
# its own contacts has a memoryless kernel, as `resume_route!` relies on for a
# window that was cut, so its contacts are drawn afresh from the pause. A
# listed route draws each pair's contact from its own kernel conditional on
# falling after the time elapsed since the window opened: a proposal that had
# not happened by the pause is only known to come later, whatever the kernel.
function _redraw_route!(route_targets, race, ri, old_max_time, traits)
    (; buffers, members) = race
    T = typeof(old_max_time)
    opened = Dict{Int, T}()
    for idx in 1:length(buffers.openings)
        opening = buffers.openings[idx]
        opening.route == ri || continue
        opened[opening.infector] = min(get(opened, opening.infector, T(Inf)), opening.open_t)
    end
    seen = Set{Int}()
    for idx in 1:length(buffers.openings)
        opening = buffers.openings[idx]
        (opening.route == ri && opening.close_t > old_max_time) || continue
        infector_id = opening.infector
        (infector_id == 0 || infector_id in seen) && continue
        push!(seen, infector_id)
        open_t = max(old_max_time, opened[infector_id])
        opening_id = _store_opening!(
            members, buffers.openings, infector_id, ri, open_t, opening.close_t
        )
        if proposes_own_contacts(route_targets)
            _propose_along!(
                route_targets, race, infector_id, opening_id, open_t,
                opening.close_t, traits, false, ri, true
            )
        else
            _propose_after!(
                route_targets, race, infector_id, opening_id, opened[infector_id],
                old_max_time, opening.close_t, traits, ri
            )
        end
    end
    return nothing
end

# The listed route's pairs of `infector_id` still uninfected, each given a
# contact time after `paused`. The scaled draw of `_traits_scaled_draw`
# conditional on exceeding the elapsed time `a` takes the log-survival
# `log(U) / m + logccdf(kernel, a)`, as the survival is `S(t)^m`.
function _propose_after!(
        route_targets, race, infector_id, opening_id, open_t, paused, close_t, traits, ri
    )
    (; state, rng, pos, processed) = race
    infector = individuals(state)[infector_id]
    elapsed = max(paused - open_t, zero(paused))
    for (target_id, kernel) in route_targets(infector_id, state)
        k = get(pos, target_id, 0)
        (k == 0 || processed[k]) && continue
        m = traits ?
            infector.infectiousness * _realised!(state, target_id).susceptibility : 1
        m <= 0 && continue
        pair_rng = stream(rng, (infector_id, target_id), (:redraw, ri, paused))
        lp = log(rand(pair_rng)) / m + logccdf(kernel, elapsed)
        cand = open_t + _time_at_log_survival(kernel, lp)
        cand < close_t || continue
        _propose!(race, k, opening_id, cand)
    end
    return nothing
end

# Whether any of the stopping rules ends the run now.
function _any_stop(rules, state)
    for rule in rules
        _should_stop(rule, state) && return true
    end
    return false
end

# What a race grows as it runs, kept by each task for its next race. A large
# outbreak grows these to hundreds of thousands of entries, and growing them
# afresh on every run allocates enough to set off a garbage collection that
# walks every person of the outbreak, several times a run. A race that throws
# leaves its buffers to be collected, and the next race starts new ones.
struct _RaceBuffers{T <: Real}
    queue::_EventQueue{T}
    best::Vector{T}
    processed::BitVector
    represents::Vector{Int}
    head::Vector{Int}
    openings::Vector{_RouteOpening{T}}
    proposals::Vector{_Pending{T}}
    pending_actions::Vector{Tuple{_DeferredAction, AbstractIntervention}}
end
function _RaceBuffers{T}() where {T}
    return _RaceBuffers{T}(
        _EventQueue{T}(), T[], falses(0), Int[], Int[], _RouteOpening{T}[], _Pending{T}[],
        Tuple{_DeferredAction, AbstractIntervention}[]
    )
end

function Base.deepcopy_internal(b::_RaceBuffers, seen::IdDict)
    return typeof(b)(
        Base.deepcopy_internal(b.queue, seen),
        Base.deepcopy_internal(b.best, seen),
        Base.deepcopy_internal(b.processed, seen),
        Base.deepcopy_internal(b.represents, seen),
        Base.deepcopy_internal(b.head, seen),
        copy(b.openings),
        Base.deepcopy_internal(b.proposals, seen),
        Base.deepcopy_internal(b.pending_actions, seen)
    )
end

_take_buffers(::Type{T}) where {T} = _take_pooled!(_RaceBuffers{T})
_return_buffers!(b::_RaceBuffers) = _return_pooled!(b)

"""
    _RaceContinuation

A race cut off by `max_time`, a stopping rule or `max_generation`, kept on
[`SimulationState`](@ref)'s `continuation` field so [`simulate`](@ref)'s
continuation method can resume where it stopped: the routes it was running,
with whatever bookkeeping a route keeps on itself (such as `MassAction`'s
cut group pairs), the members it raced over, its `contacts`/`introduction`/
`watches`/`projections`, the case and generation caps besides `max_time`
itself, and the buffers its queue and every other pending proposal live in.
`transmission` is what the transmission of the model was built from. `may_block`
is kept too, because it sized those buffers: a continuation call
whose `interventions`/`risks` would recompute it differently is refused
rather than indexing buffers sized for the old value. `cut_by_max_time` is
`false` when a stopping rule or `max_generation` ended the race rather than
`max_time`: everything up to that cap has already been let through.
[`simulate`](@ref)'s continuation method leaves such a race alone rather
than popping its leftover queue further.
"""
struct _RaceContinuation{T <: Real, RT, M, C, I, W, J, SR} <: AbstractRaceContinuation
    rts::RT
    members::M
    contacts::C
    introduction::I
    watches::W
    projections::J
    max_generation::Int
    stopping_rules::SR
    capped_generation::Bool
    max_time::T
    buffers::_RaceBuffers{T}
    may_block::Bool
    cut_by_max_time::Bool
    interventions::Tuple
    transmission::Any
    introduced::Any
end

# A copy shares the interventions and the transmission, because a continued run
# finds interventions by identity. Routes that are functions are shared with
# their windows, which hold the network and kernel. `contacts` is shared when
# every route is a function. Otherwise routes and `contacts` are copied
# together so that they see the same route state.
function Base.deepcopy_internal(c::_RaceContinuation, seen::IdDict)
    stateless = all(r -> r[2] isa Function, c.rts)
    rts = map(c.rts) do (window, route)
        route isa Function ? (window, route) :
            (Base.deepcopy_internal(window, seen), Base.deepcopy_internal(route, seen))
    end
    return typeof(c)(
        rts,
        Base.deepcopy_internal(c.members, seen),
        stateless ? c.contacts : Base.deepcopy_internal(c.contacts, seen),
        Base.deepcopy_internal(c.introduction, seen),
        Base.deepcopy_internal(c.watches, seen),
        Base.deepcopy_internal(c.projections, seen),
        c.max_generation,
        Base.deepcopy_internal(c.stopping_rules, seen),
        c.capped_generation,
        c.max_time,
        Base.deepcopy_internal(c.buffers, seen),
        c.may_block,
        c.cut_by_max_time,
        c.interventions,
        c.transmission,
        Base.deepcopy_internal(c.introduced, seen)
    )
end

# One of this task's spare objects of type `B`, or a new one. Each race takes
# its own, so two races never share one.
function _take_pooled!(::Type{B}) where {B}
    pool = get!(() -> B[], task_local_storage(), B)::Vector{B}
    return isempty(pool) ? B() : pop!(pool)
end
function _return_pooled!(b::B) where {B}
    pool = get(task_local_storage(), B, nothing)
    pool === nothing || push!(pool::Vector{B}, b)
    return nothing
end

# Fixed-population members can have competing proposals and retain route openings.
_discard_proposal!(members, best, j) = (best[j] = oftype(best[j], Inf))
_settled_proposal!(members, j) = nothing
_stale_proposal(members, processed, represents, j, p) = represents[j] != p
_event_opening(members, event, openings, proposals, may_block) =
    openings[may_block ? proposals[event.ref].opening : event.ref]
function _store_opening!(members, openings, infector, route, open_t, close_t)
    push!(openings, _RouteOpening(infector, route, open_t, close_t))
    return length(openings)
end

# Whether a blocked contact can have another proposal to try. Members in a
# fixed population can be reached along several edges or repeated contacts.
_proposal_fallback(members) = true
# The members offered actions for the whole population before the race starts.
_population_members(members) = members
# Whether a blocked proposal from `source` to `ind` is offered to the recorder.
# Members created as contacts are already listed as their infector's contacts,
# blocked or not.
_logs_blocked(members, source, ind) = true

# Draw `n` distinct people from `1:N` in memory proportional to `n` (Floyd's
# algorithm). `randperm(rng, N)` would allocate the whole population to seed a
# few cases in it.
function _distinct_draw(rng::AbstractRNG, N::Integer, n::Integer)
    rng = stream(rng, :seeds, :initial_cases)
    chosen = Set{Int}()
    sizehint!(chosen, n)
    for j in (N - n + 1):N
        t = rand(rng, 1:j)
        push!(chosen, t in chosen ? j : t)
    end
    return collect(chosen)
end

function _arrive!(race, t)
    processed = race.processed
    k = 0
    for _ in 1:16
        c = rand(race.rng, eachindex(processed))
        processed[c] || (k = c; break)
    end
    if k == 0
        free = findall(!, processed)
        isempty(free) && return nothing
        k = rand(race.rng, free)
    end
    arrival = findfirst(o -> o.route == _ARRIVAL_ROUTE, race.openings)
    return _propose!(race, k, arrival, t)
end

# Each member's position in `members`, by id.
_member_positions(members) = Dict{Int, Int}(id => k for (k, id) in enumerate(members))
# A fixed population numbered consecutively needs no table, because the
# position is the id less the first id. A table cost time and memory in
# proportion to the population on every run.
_member_positions(members::AbstractUnitRange{Int}) = _RangePositions(first(members), last(members))

struct _RangePositions
    first::Int
    last::Int
end
Base.get(p::_RangePositions, id::Integer, default) =
    p.first <= id <= p.last ? id - p.first + 1 : default
function Base.getindex(p::_RangePositions, id::Integer)
    p.first <= id <= p.last || throw(KeyError(id))
    return id - p.first + 1
end

# Call `f(window, route_targets)` on the route numbered `route`. A tuple of routes
# is walked rather than indexed, since indexing it with a running value would
# put the whole tuple on the heap.
_on_route(f::F, rts::AbstractVector, route) where {F} = f(rts[route]...)
_on_route(f::F, ::Tuple{}, route, ri = 1) where {F} = throw(BoundsError())
function _on_route(f::F, rts::Tuple, route, ri = 1) where {F}
    ri == route && return f(first(rts)...)
    return _on_route(f, Base.tail(rts), route, ri + 1)
end

# Call `_mint!`, which draws a route's own contacts for a case as it settles,
# on every route rather than one at a time. A generated function unrolls over
# `rts`'s literal length instead of looping over it or recursing through
# `Base.tail`: a `for` loop over routes of more than one type (a different
# offspring law, kernel or `until`, say) reads every visit through their
# common supertype and boxes it, and recursion deep enough to cover a few
# dozen routes defeats the compiler's inlining budget and falls back to that
# same boxing. Code indexing each route by its literal position avoids both,
# specialising every visit on its own route's concrete type regardless of how
# many routes there are or how many share a type.
@generated function _mint_all!(rts::Tuple, race, ind, max_generation)
    body = Expr(:block)
    for i in 1:length(rts.parameters)
        push!(body.args, :(_mint!(rts[$i][2], race, ind, max_generation)))
    end
    push!(body.args, nothing)
    return body
end

# Open every route a settling case reaches and offer its targets a proposal,
# unrolled over `rts`'s literal length for the same reason `_mint_all!` is.
# `ctx` bundles what every route reads alike, and `capped` threads the "cut
# off by `max_generation`" flag through the unrolled calls. `only_proposing`
# restricts the pass to routes that propose their own contacts, or to every
# other route, so a route that finds its own contacts can be opened before
# tracing runs (see the call in `_sellke_race!`) without opening any route
# twice.
@generated function _open_routes!(rts::Tuple, ctx, capped, only_proposing)
    body = Expr(:block)
    for i in 1:length(rts.parameters)
        push!(
            body.args,
            :(capped = _open_route!(rts[$i][1], rts[$i][2], $i, ctx, capped, only_proposing))
        )
    end
    push!(body.args, :(return capped))
    return body
end

function _open_route!(w, route_targets::R, ri, ctx, capped, only_proposing) where {R}
    proposes_own_contacts(route_targets) == only_proposing || return capped
    (;
        race, ind, members, openings, j, max_generation, close_keys, removable,
        watch, live, live_route, route_projections, full_snapshot, traits,
        interventions, route_applies,
    ) = ctx
    # Read from the state. Stored in `ctx` as a value, the type is only a
    # `DataType` and the `convert` below would dispatch at run time.
    T = _timetype(race.state)
    open_t = _route_open(route_targets, ind, w)
    isfinite(open_t) || return capped
    # A case at the generation bound opened this route and would otherwise
    # have transmitted along it, so the run was cut off rather than reaching
    # extinction on its own — the same distinction `max_time` draws for a
    # route it censors.
    ind.generation >= max_generation && return true
    close_t = convert(
        T, _route_close(ind, close_keys[ri], removable[ri], interventions, route_applies[ri])
    )
    opening_id = _store_opening!(members, openings, members[j], ri, open_t, close_t)
    live && _watch_opening!(watch, j, live_route[ri])
    if live_route[ri]
        proj = route_projections[ri]
        proj === nothing || (full_snapshot[ri][j] = _remember(proj(ind)))
    end
    _propose_along!(
        route_targets, race, members[j], opening_id, open_t, close_t,
        traits, live_route[ri], ri
    )
    return capped
end

# What a route needs beyond proposing along its pairs. A route over existing
# members has nothing to create, opens on its window's `from` state, records
# the case with its infector and the route's name, and needs no built-in risk
# but an aborted infection, since the per-individual traits are already in its
# draws. A route that creates contacts as it goes (`_Offspring`) answers each
# of these differently.
_mint!(route_targets, race, ind, max_generation) = nothing
# A member over existing people (every model but a branching process's
# `_Tree`, which overrides this to give birth instead) is realised here if a
# lazily populated model had not needed it before now (see
# `EpiBranch.lazily_populate!`): every popped event, blocked or settled, asks
# for its member through this, so creating it here, rather than only once it
# is finally infected, is the latest point that still comes before anything
# mutates it.
_member!(members, race, k) = _realised!(race.state, members[k])
_case_contacts(contacts, rts, race, max_generation) = contacts
_route_open(route_targets, ind, w::RouteWindow) = window_open(ind, w)
_route_may_block(route_targets) = false
_route_builtin_blocks(route_targets) = _sellke_builtin_risk_blocks
# Take back a contact the race has just found was never made, for a route that
# lists the contacts it creates on their infector. A route over a fixed
# population records no contact for a blocked proposal and has nothing to
# take back.
_withdraw_contact!(route_targets, race, parent, contact) = nothing
function _record_infection!(route_targets, infector, ind, w, named)
    push!(infector.secondary_case_ids, ind.id)
    named && (ind.state[:infection_route] = w.name)
    return nothing
end

"""
    proposes_own_contacts(route) -> Bool

For route authors: whether `route` finds its own contacts for
[`propose_along`](@ref EpiBranch.propose_along), rather than listing them for
the race to walk as `(target_id, kernel)` pairs (an adjacency list, or
anything callable that way). `false` by default. Declare `true` for a route
whose contacts are cheaper to sample than to list, such as a spatial kernel
over a large population or contact with everyone in an area: mass action
(`MassAction`) declares it for exactly this reason. A route declaring `true`
must also implement [`propose_along`](@ref EpiBranch.propose_along) and
[`route_pair_kernel`](@ref EpiBranch.route_pair_kernel), and may implement
[`pending_beyond`](@ref EpiBranch.pending_beyond).
"""
proposes_own_contacts(route) = false

"""
    propose_along(route, infector_id, state, open_t, close_t, capped, traits) -> contacts

For route authors: the infections `route` proposes from `infector_id`'s
window on this route, open at `open_t`. `close_t` is the window's close, or
the run's time limit where the window has none and `capped` is `true`;
either way, the window is `[open_t, close_t)`, so propose only contacts
before `close_t`. Returns an iterable of
`(target_id, time)` pairs, each an absolute time at which that contact would
transmit if nothing blocked it.

Only asked of a route declaring [`proposes_own_contacts`](@ref
EpiBranch.proposes_own_contacts); every other route lists its targets instead
(a `RouteWindow`'s adjacency `reach`), and the race draws each pair's contact
time itself. The race does the rest: a target already settled, or the
infector itself, is dropped from what this returns, without `route` having to
check either; the per-individual `susceptibility` and `infectiousness` `route`
reads off `individuals(state)[...]` are not scaled again afterwards. `traits`
is whether any individual in the run departs from the defaults of each, which
`route` may use to skip the pair-by-pair lookup where neither does, as mass
action does; it is only ever a hint, since reading the records directly gives
the same answer.

With `capped` set, more contacts than this proposes may exist past `close_t`:
remember enough, on `route` itself, for [`pending_beyond`](@ref
EpiBranch.pending_beyond) to answer afterwards, so the race reports a run cut
off rather than one that reached extinction it cannot vouch for.
"""
function propose_along end

"""
    route_pair_kernel(route, infector_id, target_id, state) -> Union{Nothing, Distribution}

For route authors: the contact-interval kernel between `infector_id` and
`target_id` on this route. Only asked of a route declaring
[`proposes_own_contacts`](@ref EpiBranch.proposes_own_contacts), and only for
a pair whose proposed contact was blocked by a competing risk: the race draws
that pair's next contact from this kernel, conditioned on falling after the
blocked one, exactly as it would for a route that lists its targets. Return
`nothing` for a pair this route does not reach at all. Unlike
[`propose_along`](@ref EpiBranch.propose_along)'s proposals, the race scales
this kernel's draw by the pair's own `susceptibility` and `infectiousness`
itself, so return the unscaled kernel here.
"""
function route_pair_kernel end

"""
    pending_beyond(route, state, reinfects::Bool) -> Bool

For route authors: whether `route` left proposals beyond what
[`propose_along`](@ref EpiBranch.propose_along) has already made, because a
window with no natural close was sampled only up to the run's time limit
(`propose_along`'s `capped`). `false` by default, right for a route that
proposes every contact it draws. Asked once the race has otherwise run out of
candidates, so a route that samples for efficiency, as mass action does,
answers from what it recorded during `propose_along` and the final state,
rather than leaving the race to claim an extinction it cannot vouch for.

`reinfects` is whether the model's progression can ever bring a settled host
back as a target (see [`susceptible_again_time`](@ref)): a route with members
still reachable through it, though already infected, answers `true` when one
of them could still wane and `reinfects` holds.
"""
pending_beyond(route, state, reinfects::Bool) = false

"""
    resume_route!(route, race, ri, old_max_time, traits, proposer = route)

Resume a cut race (`simulate`'s continuation method): redraw, from
`old_max_time`, whatever `route` sampled only up to the previous call's
`max_time` because a window with no natural close left it capped (the `capped`
argument of [`propose_along`](@ref EpiBranch.propose_along); see
[`pending_beyond`](@ref EpiBranch.pending_beyond)).

The default is a no-op, which suits a route that lists its targets and never
caps a window. Redrawn contacts are submitted through `proposer`
(`propose_along(proposer, ...)`). A wrapper around `route` that needs to see
them, such as a tracing wrapper recording what the race considers, passes
itself as `proposer` so that the redraw does not bypass it. A route that
overrides this must also declare it with
[`resumable_route`](@ref EpiBranch.resumable_route).

A wrapper around a route, such as a structure outside the package might write
to see the contacts the race considers, defines both methods to hand the call
to the route it wraps. It passes `race` and the other arguments on unread, and
`proposer = wrapper` so that the redraw goes through the wrapper. A route of
your own supports a resumed run only by wrapping a built-in route that does,
such as [`MassAction`](@ref EpiBranch.MassAction). `race` is internal, so do not
read its fields.
"""
resume_route!(route, race, ri, old_max_time, traits, proposer = route) = nothing

"""
    resumable_route(route) -> Bool

Whether `route` has a `resume_route!` method of
its own. If it does, a race the route leaves with a pending window
([`pending_beyond`](@ref EpiBranch.pending_beyond)) is redrawn on resume
instead of being silently dropped by the no-op default. Defaults to `false`; a
route that declares [`proposes_own_contacts`](@ref EpiBranch.proposes_own_contacts)
and a non-default `pending_beyond` overrides both. A wrapper forwards it to the
route it wraps, together with [`resume_route!`](@ref EpiBranch.resume_route!).
"""
resumable_route(route) = false

# Whether a route left contacts past the time limit that it never proposed, so
# that a race which ran out of candidates was cut off rather than extinct. A
# route that proposes every contact it draws leaves none. Dispatches to the
# public `pending_beyond` for a route that proposes its own contacts.
function _pending_beyond(route_targets, race)
    proposes_own_contacts(route_targets) || return false
    return pending_beyond(route_targets, race.state, race.reinfects)
end

# Trace the contacts in `fresh` from their infector. They were drawn after the infector settled.
function _trace_contacts_of!(state, interventions, pos, route, infector_id, fresh)
    recorded = _recorded_contacts(route)
    recorded === nothing && return nothing
    any(traces_contacts, interventions) || return nothing
    drawn = collect(fresh)
    isempty(drawn) && return nothing
    infector = individuals(state)[infector_id]
    moved = typeof(infector)[]
    _walk_ring!(
        state, infector, interventions,
        (id, st) -> id == infector_id ? drawn : recorded(id, st), pos, moved
    )
    while !isempty(moved)
        _walk_ring!(state, popfirst!(moved), interventions, recorded, pos, moved)
    end
    return nothing
end

# Propose the infections one case's window on one route leads to. The default
# asks the route for every susceptible target and its pair kernel, and draws one
# contact per pair, keeping those inside the window. A route that finds its own
# contacts (`proposes_own_contacts`), such as mass action (`MassAction`),
# answers through the public `propose_along` instead: it returns the
# `(target_id, time)` pairs themselves, and the race does the submitting and
# the processed/reinfects bookkeeping that every other route gets through
# `_propose!` below.
function _propose_along!(
        route_targets::R, race, infector_id, opening_id, open_t, close_t, traits, live, ri,
        retrace = false
    ) where {R}
    if proposes_own_contacts(route_targets)
        live && throw(
            ArgumentError(
                "a route that proposes its own contacts reads no host records, " *
                    "so none can be watched"
            )
        )
        window = close_t - open_t
        capped = !isfinite(window) && isfinite(race.max_time)
        capped && (close_t = nextfloat(race.max_time))
        proposed = _propose_own(
            route_targets, infector_id, race.state, open_t, close_t, capped, traits,
            retrace || race.reinfects || close_t > race.max_time
        )
        retrace && _trace_contacts_of!(
            race.state, race.interventions, race.pos, route_targets, infector_id, proposed
        )
        for (target_id, t) in proposed
            _propose_contact!(race, target_id, infector_id, opening_id, t)
        end
        return nothing
    end
    (;
        state, rng, pos, processed, watch, snapshot, watched_keys,
        route_projections, full_snapshot, reinfects,
    ) = race
    infector = individuals(state)[infector_id]
    proj = route_projections[ri]
    for (target_id, kernel) in route_targets(infector_id, state)
        k = get(pos, target_id, 0)
        # A settled target still draws a proposal when the progression allows
        # reinfection: `HostImmunity`, on the pop, blocks it until the target's
        # immunity has waned.
        (k == 0 || (processed[k] && !reinfects)) && continue
        # Neither branch below needs the target's record unless something
        # reads it: `live` reads its watched keys, `traits` its
        # susceptibility. Leaving both out on a plain race leaves a merely
        # proposed target unrealised on a lazily populated model (see
        # `EpiBranch.lazily_populate!`), so a run costs in proportion to the
        # contacts the outbreak actually proposes rather than to every
        # susceptible node. `_realised!` is a single pointer comparison once a
        # target has been realised, so asking it again below costs nothing
        # extra when both need it.
        if live
            # This opening's draws come from the target's record as it
            # stands now, which is what later comparisons start from.
            target = _realised!(state, target_id)
            _watch_target!(watch, opening_id, k)
            _refresh_host!(snapshot, watched_keys, target, k)
            proj === nothing || (full_snapshot[ri][k] = _remember(proj(target)))
        end
        # Both per-individual traits are rate multipliers on this
        # pair's contact interval, folded into the draw rather than
        # resolved contact by contact.
        pair_rng = stream(rng, (infector_id, target_id), (:contact, ri))
        m = traits ?
            infector.infectiousness * _realised!(state, target_id).susceptibility : 1.0
        cand = _contact_time(
            rng, race.max_time, pair_rng, kernel, m, open_t, close_t, infector_id,
            target_id, race.best[k]
        )
        cand < close_t || continue
        _propose!(race, k, opening_id, cand)
    end
    return nothing
end

# A contact with a member who is the infector is wasted, as it would be under
# any route. A settled member is wasted too, unless the progression allows
# reinfection (`race.reinfects`; see `HostImmunity`), in which case the
# proposal is still recorded and held back until their immunity has waned.
# Shared by every route that proposes a target by id rather than listing it
# for the race to walk: a route that finds its own contacts (`propose_along`)
# and a model written against `contacts_of` alike.
function _propose_contact!(race, id, infector_id, opening_id, t)
    id == infector_id && return nothing
    k = race.pos[id]
    race.processed[k] && !race.reinfects && return nothing
    return _propose!(race, k, opening_id, t)
end

# Record a proposal through the race's own queues.
_propose!(race, k, opening_id, t) = _propose_member!(race.members, race, k, opening_id, t)

function _propose_member!(members, race, k, opening_id, t)
    return _propose!(
        race.queue, race.proposals, race.head, race.best, race.represents,
        k, opening_id, _time_value(t), race.may_block
    )
end

"""
    sellke_race!(state, members, rng, sim_opts; kwargs...) -> state

Run the Sellke/Dijkstra continuous-time competing-risks race over the individuals
`members` (global ids) and return `state`. `seed!(best, members, rng)` fills the candidate infection
times `best` (indexed `1:length(members)`) with exogenous introductions or a seed.
`targets(infective_id, state)` yields `(target_id, kernel)` for the contacts an
infective can reach, each with its pairwise contact-interval kernel. Members are
processed in increasing infection time (each pop is final); on processing, the
case's natural history is stamped and it exposes still-susceptible targets with a
`from`-timed contact interval accepted inside its infectious window. Each case's
`interventions` are resolved after its natural history, and any that remove it
from transmission (isolation, quarantine on being traced) shorten that window.

Each proposed infection is then put to the composed competing risks — the
model's own `risks` (what [`transmission_risks`](@ref) reports) and the
interventions — and declined if any of them blocks it. The pair goes on meeting:
a declined contact is followed by a further draw on the same edge, so blocking a
fraction of a pair's contacts thins that pair's hazard by the same fraction.
Per-individual susceptibility and infectiousness reach the same thinning through
the contact-interval draw, which turns a pair's survival `S(t)` into `S(t)^m`,
so they are not resolved here. A block that is certain and does not fade —
a constant `block_probability` of 1 past its `event_time`, neither given as
a `Distribution` or function that could read differently later — answers every
later proposal on the pair the same way, so the race stops proposing for it
instead of redrawing towards a foregone block, unless `recorder` ([`records_contacts`](@ref
EpiBranch.records_contacts)) says the pair's draws still matter; the pair
remains in each other's contacts for tracing and ring construction either
way, which read that relationship rather than the proposals.

A model with several transmission routes passes `routes`, a collection of
`(RouteWindow, targets)` pairs, in place of `from`/`until`/`targets`. Each route
opens and closes on its own window, and the interventions'
removals and removal risks such as isolation can cut any of them;
[`risk_applies`](@ref) decides which interventions reach each one by
its `name`, so a measure can close one route and leave another open. A case
infected along one of these routes has the route's `name` in its
`:infection_route`, which `linelist` reports. The single-window shorthand has
no named route and writes nothing.

`watches` names the host records each route's kernel reads, one tuple of
`individual.state` keys per route in route order, as
[`watched_records`](@ref EpiBranch.watched_records) reports them. A route that
watches nothing draws from hazards fixed for the run and its contacts are never
redrawn; `nothing`, the default, is a model with no such kernel at all.

`projections` names each route's projection in the same order, as
[`kernel_projection`](@ref EpiBranch.kernel_projection) reports it, or
`nothing` for a route with no live kernel. A route with a projection is
tracked even when it watches nothing: after a case's interventions resolve,
the race re-projects every host a pending or future draw still reads and
compares the result against what it read last, throwing when it has changed
without any of the route's declared `watches` moving — the declaration is
checked rather than trusted. `nothing`, the default, is a model with no such
kernel at all.

`introduction`, when given, is the `(kernel, until)` of the community hazard the
model seeded its members from: the contact-interval distribution of an
introduction from outside the population, and the time the introduction window
closes. The kernel can also differ between people, as a vector indexed by
host id or a function of the host id, each giving a rate or a distribution,
as an [`IntroductionHazard`](@ref)'s `rate` takes them. It says that a seeded time is a community
introduction rather than an index case, so the risks that act on the person are resolved against it — a
vaccinated person is protected from the community as from a neighbour — and a
blocked introduction is followed by the next one from the same hazard. The risks
of isolation and quarantine are not: they
stand in for removing an infector, and the source of an introduction is outside
the population. Omit `introduction` for a model whose seeds are index cases, which
are put to no risk at all. `arrivals`, a vector of days, are introduced cases:
each infects a member chosen at random from those not yet infected on its day.
`seeded`, the ids of chosen initial cases, are
seeded as index cases even when `introduction` is given: infected at the seed
whatever the risks, and recorded with `:seeded` set rather than as
introductions. A model that gives `introduction` and also seeds chosen initial
cases must pass them as `seeded`: left out, they are recorded as community
introductions and put to the risks. The `:infection_route` is `:external` for a community
introduction and `:arrival` for an arrival.

A `progression` whose transitions can reach `:susceptible_again` (see
[`susceptible_again_time`](@ref)) lets a settled member become a target once
more: every proposal still pending for them, from a household-mate still
infectious or a repeated community introduction, is held back by
[`HostImmunity`](@ref EpiBranch.HostImmunity) exactly as a blocked contact is,
and goes through once their immunity has waned. The earlier infection is kept
on [`Individual.episodes`](@ref Individual) via [`close_episode!`](@ref). A
progression that never sets `susceptible_again_time` costs nothing extra: no
settled member is ever offered again.

`max_time` ends the race at that time: individuals whose infection would fall
later are left uninfected, and the state is exactly the state of the full
run restricted to infections up to `max_time`. The exception is a mass-action route
(`MassAction`) whose infectious window never closes, which samples its contacts
only up to `max_time`: there the cut run is a draw of the same process rather
than the same draw. Returns `true` when the race ran
until no candidate infection remained (the population reached extinction) and
`false` when it was cut off at `max_time` with candidates still pending.

`max_generation` drops a settled case's own proposals once its generation
reaches it, leaving every case beyond that depth undrawn; everything at or
within the bound still runs to its own extinction or `max_time`.
`stopping_rules` is polled with [`should_stop`](@ref) once a case settles, for
whatever a caller's `max_time`/`max_generation` do not already cover (see
[`honoured_without_should_stop`](@ref EpiBranch.honoured_without_should_stop));
the race ends there too, also returning `false`.

`contacts(infective_id, state)` yields the ids of everyone that case was in
contact with, whether or not transmission followed, which is what contact
tracing acts on; it is therefore usually wider than `targets`, which yields only
those still susceptible. Omit it when the model has no interventions that trace.
A model whose contacts can come about later than the case's infection, such as
at a funeral, yields `(id, time)` pairs instead, where `time` is when that
person became a contact (`-Inf` for a standing relationship); it reaches the
interventions as `trace_contacts!`'s `not_before`. A model that passes `routes`
builds `contacts` with [`route_contacts`](@ref EpiBranch.route_contacts), which applies
the `traceable` and `contacts_from` of each route; a hand-written `contacts` ignores both.

The contact-interval `kernel` must be a **non-negative** distribution: the
"each pop is final" invariant relies on a candidate time `open_t + dt` never
preceding the infector's own window-open (`dt ≥ 0`). A kernel with support on
the negatives would break the shortest-path race with no error.

`max_time`, `max_generation` and `stopping_rules` are resolved from `sim_opts`
rather than passed. Once the race ends, the aggregate bookkeeping of `state`
(`cumulative_cases`, `max_infection_time`, `extinct`) is reconciled from the
per-individual state the race wrote directly, so a model with its own
simulation loop need not do so. The remaining keywords are `seed!`, `targets`
or `routes`, `from`, `until`, `interventions`, `contacts`, `risks`,
`introduction`, `arrivals`, `introduced`, `seeded`, `watches`, `projections`,
`recorder`. `introduced` is the [`IntroducedCases`](@ref) of the model. Without it, a
continued race draws no further arrivals.
"""
function sellke_race!(
        state::SimulationState, members::AbstractVector{Int},
        rng::AbstractRNG, sim_opts::SimOpts; kwargs...
    )
    extinct = _sellke_race!(
        state, members, rng; max_time = _max_time(sim_opts),
        max_generation = _max_generation(sim_opts),
        stopping_rules = _poll_rules(sim_opts), kwargs...
    )
    return _reconcile_sellke_bookkeeping!(state, extinct)
end
