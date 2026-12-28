# Every model calls one set of per-case intervention hooks: `trace_contacts!`
# with an infector and the contacts it reached, `intervention_actions` for
# actions with a delivery time, and `keep_active` for which traced contacts a
# ring grows from.

# Records, on each contact, the infector it was offered with and the state the
# hook saw, and on each `keep_active` call whether every target came from one
# infector.
struct _RecordCaseHooks <: AbstractIntervention end
function EpiBranch.trace_contacts!(::_RecordCaseHooks, state, infector, contacts)
    for c in contacts
        c.state[:_offered_by] = infector.id
        c.state[:_offered_clock] = state.max_infection_time
        c.state[:_offered_count] = state.cumulative_cases
    end
    return nothing
end
function EpiBranch.keep_active(::_RecordCaseHooks, state, targets, is_new)
    push!(
        get!(Vector{Bool}, state.scratch, :_one_infector_per_call),
        length(unique(t.parent_id for t in targets)) == 1
    )
    return ()
end

# Records on each contact the infector that traced it, and nothing else.
struct _TraceOnly <: AbstractIntervention end
function EpiBranch.trace_contacts!(::_TraceOnly, state, infector, contacts)
    for c in contacts
        c.state[:_traced_from] = infector.id
    end
    return nothing
end

# Doses every contact it is offered at a fixed time, through actions alone.
struct _ActionsOnly <: AbstractIntervention end
EpiBranch.discovers_actions(::_ActionsOnly) = true
function EpiBranch.intervention_actions(::_ActionsOnly, state, candidates)
    return [
        EpiBranch.InterventionAction(c, 3.0, (ind, at, st) -> ind.state[:_served_at] = at)
            for c in candidates
    ]
end

_case_hook_model(ivs) = ModelSpec(
    BranchingProcess(Poisson(2.0), Exponential(3.0)); interventions = ivs
)

@testset "Per-case intervention hooks" begin
    @testset "trace_contacts! is called once per case with its own contacts" begin
        state = simulate(
            _case_hook_model([_RecordCaseHooks()]);
            max_cases = 200, max_generations = 6, rng = StableRNG(11)
        )
        contacts = filter(ind -> ind.parent_id != 0, individuals(state))
        offered = filter(ind -> haskey(ind.state, :_offered_by), contacts)
        @test !isempty(contacts)
        @test length(offered) == length(contacts)
        @test all(ind -> ind.state[:_offered_by] == ind.parent_id, offered)
        # The hook sees the infector's own clock, as `resolve_individual!` does.
        @test all(
            ind -> ind.state[:_offered_clock] ==
                individuals(state)[ind.parent_id].infection_time, offered
        )
        # The count is the infector's place among the cases infected up to it.
        cases = filter(is_infected, individuals(state))
        for ind in offered
            infector = individuals(state)[ind.parent_id]
            @test ind.state[:_offered_count] ==
                count(c -> c.infection_time <= infector.infection_time, cases)
        end
        @test state.max_infection_time == maximum(ind.infection_time for ind in cases)
        @test all(state.scratch[:_one_infector_per_call])
    end

    @testset "A schedule gates tracing at the infector's own clock" begin
        state = simulate(
            _case_hook_model([Scheduled(_RecordCaseHooks(); start_time = 5.0)]);
            max_cases = 200, max_generations = 6, rng = StableRNG(15)
        )
        contacts = filter(ind -> ind.parent_id != 0, individuals(state))
        infected_from(ind) = individuals(state)[ind.parent_id].infection_time
        @test any(ind -> infected_from(ind) < 5.0, contacts)
        @test any(ind -> infected_from(ind) >= 5.0, contacts)
        @test all(
            ind -> haskey(ind.state, :_offered_by) == (infected_from(ind) >= 5.0),
            contacts
        )
    end

    @testset "Writing trace_contacts! is enough for the race to call it" begin
        @test EpiBranch.traces_contacts(_TraceOnly())
        @test !EpiBranch.traces_contacts(_ActionsOnly())
        # Node 1 is seeded at 0 and reaches node 2 at 1, which reaches node 3
        # at 2. `contacts` names every graph neighbour regardless of its own
        # infection status, so each settling case retraces its neighbours even
        # once they are themselves already settled: node 2 traces node 1 back
        # when it settles, and node 3 retraces node 2 in turn, overwriting the
        # `_traced_from` node 1 set first.
        interventions = AbstractIntervention[_TraceOnly()]
        rng = StableRNG(18)
        state = empty_state(BranchingProcess(Poisson(1.0), Exponential(1.0)); rng = rng)
        EpiBranch.add_individuals!(state, 3, interventions)
        neighbours = Dict(1 => [2], 2 => [1, 3], 3 => [2])
        targets(inf, st) = (
            (to, Dirac(1.0)) for to in neighbours[inf]
                if !get(individuals(st)[to].state, :infected, false)
        )
        race!(
            state, [1, 2, 3], rng;
            routes = ((RouteWindow(:one; kernel = Dirac(1.0)), targets),),
            interventions, contacts = (inf, st) -> neighbours[inf]
        )
        @test individuals(state)[1].state[:_traced_from] == 2
        @test individuals(state)[2].state[:_traced_from] == 3
        @test individuals(state)[3].state[:_traced_from] == 2
    end

    @testset "An intervention with only intervention_actions acts" begin
        state = simulate(
            _case_hook_model([_ActionsOnly()]);
            max_cases = 50, max_generations = 4, rng = StableRNG(12)
        )
        # A case's contacts are offered to it when the case settles, and an
        # action cannot be dated before then: those of cases settled by day 3
        # are served on day 3, and those of later cases are not.
        contacts = filter(ind -> ind.parent_id != 0, individuals(state))
        early(ind) = individuals(state)[ind.parent_id].infection_time <= 3.0
        @test any(early, contacts)
        @test any(!early, contacts)
        @test all(
            ind -> get(ind.state, :_served_at, nothing) == (early(ind) ? 3.0 : nothing),
            contacts
        )
    end

    @testset "A node reached by a case and a ring member keeps the wider ring" begin
        state = empty_state(BranchingProcess(Poisson(1.0)); rng = StableRNG(20))
        case = Individual(id = 1, infection_time = 0.0)
        case.state[:onset_time] = 1.0
        case.state[:asymptomatic] = false
        set_isolated!(case, 2.0; release_time = Inf)
        member = Individual(id = 2, parent_id = 1, infection_time = 1.0)
        node = Individual(id = 3, parent_id = 1, infection_time = 3.0)
        append!(individuals(state), [case, member, node])
        ct = ContactTracing(
            probability = 1.0, delay = Dirac(0.5),
            action = FlagOnly(), depth = 2
        )
        EpiBranch.initialise_individual!(ct, member, state)
        EpiBranch.initialise_individual!(ct, node, state)
        EpiBranch.trace_contacts!(ct, state, case, [member, node])
        member.state[:infected] = false
        @test node.state[:_ring_remaining] == 1
        EpiBranch.trace_contacts!(ct, state, member, [node])
        @test node.state[:_ring_remaining] == 1
    end

    @testset "A flag that reaches a case already settled still isolates them" begin
        # A contact infected before the case who names them has settled, and
        # been given an isolation, before the trace flags them.
        flag_delay, own_delay = 0.5, 3.0
        tracing = ContactTracing(OnSymptomOnset(), 1.0, 0.1, FlagOnly(delay = flag_delay))
        for isolation in (
                Isolation(delay = own_delay, duration = Inf),
                Scheduled(Isolation(delay = own_delay, duration = Inf); start_time = 0.0),
            )
            model = ModelSpec(
                HomogeneousProcess(transmission_rate = 1.0, population_size = 30);
                attributes = clinical_presentation(incubation_period = 0.2),
                progression = [
                    Transition(:recovered; from = :infection, delay = 6.0, terminal = true),
                ],
                interventions = [tracing, isolation]
            )
            due_through_flag = 0
            named_by_later_cases = 0
            for seed in 1:40
                state = simulate(
                    model; n_initial = 2, max_time = 8.0, rng = StableRNG(seed)
                )
                people = individuals(state)
                for person in people
                    is_infected(person) || continue
                    flagged = EpiBranch.traced_isolation_time(person)
                    onset = onset_time(person)
                    (isfinite(flagged) && !isnan(onset)) || continue
                    due = max(onset, flagged) + flag_delay
                    due < onset + own_delay || continue
                    due_through_flag += 1
                    named_by_later_cases += all(
                        people[t].infection_time > person.infection_time
                            for t in person.state[:tracers]
                    )
                    @test isolation_time(person) <= due + 1.0e-9
                end
            end
            @test due_through_flag > 100
            @test named_by_later_cases > 0
        end
    end
end

# Records the start of a person's isolation at each late trace. One placed
# before the isolation and one after it show what the trace did to it.
struct IsolationStartProbe <: EpiBranch.AbstractIntervention
    starts::Vector{Float64}
end
IsolationStartProbe() = IsolationStartProbe(Float64[])
function EpiBranch.on_late_trace!(probe::IsolationStartProbe, individual, state)
    push!(probe.starts, get(individual.state, :_isolation_start, Inf))
    return nothing
end

@testset "A late trace does not cost a person the isolation they had" begin
    tracing = ContactTracing(OnSymptomOnset(), 1.0, 0.1, FlagOnly(delay = 0.5))
    isolation() = Isolation(delay = 3.0, duration = Inf)
    own_starts(state) = [
        get(person.state, :_isolation_start, Inf) for person in individuals(state)
    ]
    over_budget(rationed, state) = sum(
        max(0, capacity_usage(rationed, state, t).used - 1) for t in 0.5:1:10.5
    )
    # Each of these refuses some of the earlier isolations a flag asks for.
    # `refused` counts the isolations left standing that it should have refused.
    for (make, moves, refused) in (
            (
                () -> Scheduled(isolation(); start_time = 2.0), true,
                (rationed, state) -> count(<(2.0), own_starts(state)),
            ),
            (
                () -> CapacityConstrained(
                    isolation(); budget_per_period = 1, period = 1.0,
                    unused_budget = ExpireUnused()
                ),
                true,
                over_budget,
            ),
            (() -> HeldCapacity(isolation(); capacity = 1000), true, (rationed, state) -> 0),
            # Nested either way round, the budget still counts an isolation
            # that a late trace moved or that was put back.
            (
                () -> CapacityConstrained(
                    Scheduled(isolation(); start_time = 2.0);
                    budget_per_period = 1, period = 1.0, unused_budget = ExpireUnused()
                ),
                true,
                (rationed, state) -> count(<(2.0), own_starts(state)) + over_budget(
                    rationed, state
                ),
            ),
            (
                () -> Scheduled(
                    CapacityConstrained(
                        isolation(); budget_per_period = 1, period = 1.0,
                        unused_budget = ExpireUnused()
                    );
                    start_time = 2.0
                ),
                true,
                (rationed, state) -> count(<(2.0), own_starts(state)) + over_budget(
                    rationed.intervention, state
                ),
            ),
        )
        lost = 0
        moved = 0
        later = 0
        beyond = 0
        for seed in 1:60
            before, after = IsolationStartProbe(), IsolationStartProbe()
            rationed = make()
            model = ModelSpec(
                HomogeneousProcess(transmission_rate = 1.0, population_size = 30);
                attributes = clinical_presentation(incubation_period = 0.2),
                progression = [
                    Transition(:recovered; from = :infection, delay = 6.0, terminal = true),
                ],
                interventions = [tracing, before, rationed, after]
            )
            state = simulate(model; n_initial = 2, max_time = 8.0, rng = StableRNG(seed))
            lost += count(isfinite.(before.starts) .& .!isfinite.(after.starts))
            moved += count(after.starts .< before.starts)
            later += count(after.starts .> before.starts)
            beyond += refused(rationed, state)
        end
        @test lost == 0
        @test later == 0
        @test (moved > 0) == moves
        @test beyond == 0
    end
end

# Records a person's own isolation, start and release, at each late trace.
struct IsolationSpanProbe{I} <: EpiBranch.AbstractIntervention
    isolation::I
    spans::Vector{Tuple{Float64, Float64}}
end
IsolationSpanProbe(isolation) = IsolationSpanProbe(isolation, Tuple{Float64, Float64}[])
function EpiBranch.on_late_trace!(probe::IsolationSpanProbe, individual, state)
    standing = EpiBranch.standing_effect(probe.isolation, individual)
    push!(probe.spans, standing === nothing ? (Inf, Inf) : (standing[3], standing[4]))
    return nothing
end

@testset "An isolation a late trace moves keeps the duration it was given" begin
    tracing = ContactTracing(OnSymptomOnset(), 1.0, 0.1, FlagOnly(delay = 0.5))
    moved = 0
    for seed in 1:40
        isolation = Isolation(delay = 3.0, duration = (rng, person) -> 1 + 4 * rand(rng))
        before, after = IsolationSpanProbe(isolation), IsolationSpanProbe(isolation)
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 1.0, population_size = 30);
            attributes = clinical_presentation(incubation_period = 0.2),
            progression = [
                Transition(:recovered; from = :infection, delay = 6.0, terminal = true),
            ],
            interventions = [tracing, before, isolation, after]
        )
        simulate(model; n_initial = 2, max_time = 8.0, rng = StableRNG(seed))
        for (was, is) in zip(before.spans, after.spans)
            is[1] < was[1] || continue
            moved += 1
            @test is[2] - is[1] ≈ was[2] - was[1]
        end
    end
    @test moved > 0
end

@testset "A refused isolation is proposed again only for a flag the budget may admit" begin
    tracing = ContactTracing(OnSymptomOnset(), 1.0, 0.1, FlagOnly(delay = 0.5))
    rng = StableRNG(3)
    neighbours = [Int[] for _ in 1:400]
    for i in 1:400, _ in 1:6
        j = rand(rng, 1:400)
        (j == i || j in neighbours[i]) && continue
        push!(neighbours[i], j)
        push!(neighbours[j], i)
    end
    draws = Dict{Int, Int}()
    isolation = Isolation(
        delay = 3.0,
        duration = (rng, person) -> (draws[person.id] = get(draws, person.id, 0) + 1; 20.0)
    )
    model = ModelSpec(
        NetworkProcess(neighbours, Exponential(2.0));
        attributes = clinical_presentation(incubation_period = 0.2),
        progression = [
            Transition(:recovered; from = :infection, delay = 6.0, terminal = true),
        ],
        interventions = [
            tracing,
            CapacityConstrained(
                isolation; budget_per_period = 2, period = 1.0,
                unused_budget = ExpireUnused()
            ),
        ]
    )
    state = simulate(model; n_initial = 5, rng = StableRNG(1))
    cases = count(is_infected, individuals(state))
    @test cases > 200
    # Each proposal draws a duration. A person is flagged by seven cases on
    # average, but flags in one period are refused together, so a person is
    # proposed once for each period the flags and their own onset fall in.
    @test sum(values(draws)) > cases
    for person in individuals(state)
        onset = onset_time(person)
        isnan(onset) && continue
        flags = get(person.state, :_traced_isolation_windows, ())
        periods = Set(floor(Int, max(time, onset) + delay) for (time, _, delay) in flags)
        push!(periods, floor(Int, onset + 3.0))
        @test get(draws, person.id, 0) <= length(periods)
    end
end

# A person who has settled, with the flags tracing has left on them.
function _flagged_person(id, onset, flags...; test_positive = false)
    person = Individual(
        id = id,
        state = Dict{Symbol, Any}(
            :test_positive => test_positive, :onset_time => onset, :asymptomatic => false
        )
    )
    for time in flags
        EpiBranch.flag_for_isolation!(person, time)
    end
    return person
end

@testset "A refused flag does not leave out a later time the wrapper admits" begin
    draws = Dict{Int, Int}()
    counted = (rng, person) -> (draws[person.id] = get(draws, person.id, 0) + 1; Inf)
    @testset "Scheduled, at settling" begin
        for (person, expected) in (
                # The flag at 1 is before the schedule opens. The one at 5 is not.
                (_flagged_person(1, 0.5, 1.0, 5.0), 5.0),
                # Nor does a refused flag keep the person's own test-time isolation.
                (_flagged_person(2, 0.5, 1.0; test_positive = true), 4.5),
            )
            iso = Isolation(delay = Dirac(4.0), duration = Inf)
            state = empty_state()
            push!(individuals(state), person)
            EpiBranch.resolve_individual!(Scheduled(iso; start_time = 3.0), person, state)
            @test isolation_time(person) == expected
        end
    end
    @testset "CapacityConstrained, at settling and at a late trace" begin
        empty!(draws)
        iso = Isolation(delay = Dirac(4.0), duration = counted)
        cc = CapacityConstrained(
            iso; budget_per_period = 1, period = 1.0, unused_budget = ExpireUnused()
        )
        state = empty_state()
        first_in_period = _flagged_person(1, 0.05, 0.1)
        settled = _flagged_person(2, 0.05, 0.5, 0.8, 1.5)
        unflagged = _flagged_person(3, 0.05)
        append!(individuals(state), [first_in_period, settled, unflagged])
        for person in (first_in_period, settled, unflagged)
            EpiBranch.resolve_individual!(cc, person, state)
        end
        @test isolation_time(first_in_period) == 0.1
        # 0.5 is refused as the period is full, 0.8 is not tried, 1.5 is admitted.
        @test isolation_time(settled) == 1.5
        @test draws[2] == 2
        # The same flags arriving after the person settled.
        @test isolation_time(unflagged) == Inf
        foreach(t -> EpiBranch.flag_for_isolation!(unflagged, t), (0.5, 0.8, 2.5))
        state.max_infection_time = 0.0
        EpiBranch.on_late_trace!(cc, unflagged, state)
        @test isolation_time(unflagged) == 2.5
        @test draws[3] == 2
    end
end

@testset "A late flag moves an isolation under HeldCapacity" begin
    iso = Isolation(delay = Dirac(4.0), duration = 10.0)
    hc = HeldCapacity(iso; capacity = 1)
    state = empty_state()
    person = _flagged_person(1, 0.2, 5.0)
    other = _flagged_person(2, 0.2, 12.0)
    append!(individuals(state), [person, other])
    EpiBranch.resolve_individual!(hc, person, state)
    @test isolation_time(person) == 5.0
    # Its own place does not stand in the way of the earlier one.
    EpiBranch.flag_for_isolation!(person, 2.0)
    state.max_infection_time = 0.0
    EpiBranch.on_late_trace!(hc, person, state)
    @test isolation_time(person) == 2.0
    @test EpiBranch.held_usage(hc, state, 11.0).held == 1
    @test EpiBranch.held_usage(hc, state, 13.0).held == 0
    # An earlier time that clashes with another stay is refused, and the
    # person keeps the place they had.
    EpiBranch.resolve_individual!(hc, other, state)
    @test isolation_time(other) == 12.0
    EpiBranch.flag_for_isolation!(other, 5.0)
    EpiBranch.on_late_trace!(hc, other, state)
    @test isolation_time(other) == 12.0
    @test EpiBranch.held_usage(hc, state, 6.0).held == 1
    @test EpiBranch.held_usage(hc, state, 15.0).held == 1
end

# Watches, ahead of the isolation, for a late flag that can still be met: one
# for a time at or after the clock and before the person's isolation.
struct FlagWatch <: EpiBranch.AbstractIntervention
    seen::Dict{Int, Int}
    due::Dict{Int, Float64}
end
# Records, after the isolation, whether the flag the watch found was met.
struct FlagCheck <: EpiBranch.AbstractIntervention
    watch::FlagWatch
    met::Vector{Bool}
end
function EpiBranch.resolve_individual!(watch::FlagWatch, individual, state)
    watch.seen[individual.id] =
        length(get(individual.state, :_traced_isolation_windows, ()))
    return nothing
end
function EpiBranch.on_late_trace!(watch::FlagWatch, individual, state)
    delete!(watch.due, individual.id)
    flags = get(individual.state, :_traced_isolation_windows, ())
    unread = flags[(get(watch.seen, individual.id, 0) + 1):end]
    watch.seen[individual.id] = length(flags)
    onset = onset_time(individual)
    dues = [max(time, onset) + delay for (time, until, delay) in unread if onset <= until]
    filter!(>=(state.max_infection_time), dues)
    isempty(dues) && return nothing
    # A flag does not move the isolation of a person in quarantine.
    haskey(individual.state, :_quarantine_stretches) && return nothing
    minimum(dues) < get(individual.state, :_isolation_start, Inf) || return nothing
    watch.due[individual.id] = minimum(dues)
    return nothing
end
function EpiBranch.on_late_trace!(check::FlagCheck, individual, state)
    due = pop!(check.watch.due, individual.id, nothing)
    due === nothing && return nothing
    push!(check.met, get(individual.state, :_isolation_start, Inf) <= due + 1.0e-9)
    return nothing
end

@testset "A flag already past does not stand in the way of one that can be met" begin
    neighbours = let rng = StableRNG(7), lists = [Int[] for _ in 1:60]
        for i in 1:60, j in (i + 1):60
            rand(rng) < 0.12 && (push!(lists[i], j); push!(lists[j], i))
        end
        lists
    end
    # A ring's second hop flags a contact from the trace time of the case in
    # between, which can be before the clock.
    tracing = ContactTracing(
        OnSymptomOnset(), 0.5, 0.1, FlagOnly(delay = 0.5); depth = 2
    )
    met = Bool[]
    for seed in 1:200
        watch = FlagWatch(Dict{Int, Int}(), Dict{Int, Float64}())
        model = ModelSpec(
            NetworkProcess(neighbours, Exponential(2.0));
            attributes = clinical_presentation(incubation_period = 0.2),
            progression = [
                Transition(:recovered; from = :infection, delay = 6.0, terminal = true),
            ],
            interventions = [
                tracing, watch, Isolation(delay = 3.0, duration = Inf),
                FlagCheck(watch, met),
            ]
        )
        simulate(model; n_initial = 2, max_time = 12.0, rng = StableRNG(seed))
    end
    @test length(met) > 500
    @test all(met)
end

# Counts the late traces passed on for a case still being settled.
struct UnsettledTraces <: EpiBranch.AbstractIntervention
    count::Base.RefValue{Int}
end
function EpiBranch.on_late_trace!(probe::UnsettledTraces, individual, state)
    EpiBranch.is_settled(state, individual) || (probe.count[] += 1)
    return nothing
end

@testset "A flag from the walk back to a case's own infector is met" begin
    # Tracing back isolates the infector, who only then becomes eligible for
    # forward tracing. That walk flags the case being settled, after its own
    # interventions were resolved. Nobody is isolated except through a flag.
    met = Bool[]
    unsettled = UnsettledTraces(Ref(0))
    for seed in 1:100
        watch = FlagWatch(Dict{Int, Int}(), Dict{Int, Float64}())
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 1.0, population_size = 40);
            attributes = clinical_presentation(incubation_period = 0.2),
            progression = [
                Transition(:recovered; from = :infection, delay = 6.0, terminal = true),
            ],
            interventions = [
                SourceTracing(OnSymptomOnset(), 1.0, 0.1, Quarantine(duration = 1.0)),
                ContactTracing(OnIsolation(), 1.0, 0.1, FlagOnly(delay = 0.5)),
                watch, unsettled,
                Isolation(delay = 3.0, duration = 2.0, test_sensitivity = 0.0),
                FlagCheck(watch, met),
            ]
        )
        simulate(model; n_initial = 2, max_time = 12.0, rng = StableRNG(seed))
    end
    @test unsettled.count[] > 100
    @test length(met) > 100
    @test all(met)
end

# Sets an effect when a case settles and has a late trace to act on, but does
# not say how to put the effect back.
struct EffectWithNoWayBack <: EpiBranch.AbstractIntervention
    standing_at_late_trace::Vector{Bool}
end
EpiBranch.required_fields(::EffectWithNoWayBack) = Symbol[]
function EpiBranch.resolve_individual!(::EffectWithNoWayBack, individual, state)
    individual.state[:no_way_back_at] = individual.infection_time + 3.0
    return nothing
end
function EpiBranch.intervention_time(::EffectWithNoWayBack, individual::Individual)
    return get(individual.state, :no_way_back_at, Inf)
end
function EpiBranch.reset!(::EffectWithNoWayBack, individual::Individual)
    delete!(individual.state, :no_way_back_at)
    return nothing
end
function EpiBranch.on_late_trace!(effect::EffectWithNoWayBack, individual, state)
    push!(effect.standing_at_late_trace, haskey(individual.state, :no_way_back_at))
    return nothing
end

@testset "A schedule passes on no late trace for an effect it could not put back" begin
    tracing = ContactTracing(OnSymptomOnset(), 1.0, 0.1, FlagOnly(delay = 0.5))
    for (wrap, passed_on) in (identity => true, (e -> Scheduled(e; start_time = 2.0)) => false)
        effect = EffectWithNoWayBack(Bool[])
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 1.0, population_size = 30);
            attributes = clinical_presentation(incubation_period = 0.2),
            progression = [
                Transition(:recovered; from = :infection, delay = 6.0, terminal = true),
            ],
            interventions = [tracing, wrap(effect)]
        )
        for seed in 1:20
            simulate(model; n_initial = 2, max_time = 8.0, rng = StableRNG(seed))
        end
        @test any(effect.standing_at_late_trace) == passed_on
    end
end

@testset "A late trace moves no isolation to a time already past" begin
    progression = [Transition(:recovered; from = :infection, delay = 6.0, terminal = true)]
    attributes = clinical_presentation(incubation_period = 0.2)
    isolation = Isolation(delay = 3.0, duration = Inf)
    flagging(probability; depth = 1) = ContactTracing(
        OnSymptomOnset(), probability, 0.1, FlagOnly(delay = 0.5); depth
    )
    neighbours = let rng = StableRNG(7), lists = [Int[] for _ in 1:60]
        for i in 1:60, j in (i + 1):60
            rand(rng) < 0.12 && (push!(lists[i], j); push!(lists[j], i))
        end
        lists
    end
    for (model, max_time) in (
            # A quarantining tracer beside a flagging one.
            ModelSpec(
                HomogeneousProcess(transmission_rate = 1.0, population_size = 30);
                attributes, progression,
                interventions = [
                    ContactTracing(OnSymptomOnset(), 0.5, 0.1, Quarantine(duration = 1.0)),
                    flagging(1.0), isolation,
                ]
            ) => 8.0,
            # A ring's second hop flags a contact from the trace time of the
            # case in between, which can be before the clock.
            ModelSpec(
                NetworkProcess(neighbours, Exponential(2.0));
                attributes, progression,
                interventions = [flagging(0.5; depth = 2), isolation]
            ) => 12.0,
        )
        infected_while_infector_isolated = 0
        for seed in 1:60
            people = individuals(
                simulate(model; n_initial = 2, max_time, rng = StableRNG(seed))
            )
            for person in people
                is_infected(person) || continue
                1 <= person.parent_id <= length(people) || continue
                start = get(people[person.parent_id].state, :_isolation_start, Inf)
                infected_while_infector_isolated += person.infection_time > start + 1.0e-9
            end
        end
        @test infected_while_infector_isolated == 0
    end
end

# Placed either side of an `Isolation`, the pair records each quarantined
# person's own isolation start before and after a late trace reaches it.
struct QuarantinedStartProbe <: EpiBranch.AbstractIntervention
    starts::Dict{Int, Float64}
    moved::Base.RefValue{Int}
    seen::Base.RefValue{Int}
    after::Bool
end
function EpiBranch.on_late_trace!(probe::QuarantinedStartProbe, individual, state)
    start = get(individual.state, :_isolation_start, Inf)
    if !probe.after
        delete!(probe.starts, individual.id)
        EpiBranch._quarantine_stands(individual) && (probe.starts[individual.id] = start)
        return nothing
    end
    before = get(probe.starts, individual.id, nothing)
    before === nothing && return nothing
    probe.seen[] += 1
    probe.moved[] += start != before
    return nothing
end

@testset "A late trace leaves a quarantined person's isolation where it is" begin
    starts, moved, seen = Dict{Int, Float64}(), Ref(0), Ref(0)
    model = ModelSpec(
        HomogeneousProcess(transmission_rate = 1.0, population_size = 30);
        attributes = clinical_presentation(incubation_period = 0.2),
        progression = [
            Transition(:recovered; from = :infection, delay = 6.0, terminal = true),
        ],
        interventions = [
            ContactTracing(OnSymptomOnset(), 0.5, 0.1, Quarantine(duration = 1.0)),
            ContactTracing(OnSymptomOnset(), 1.0, 0.1, FlagOnly(delay = 0.5)),
            QuarantinedStartProbe(starts, moved, seen, false),
            Isolation(delay = 3.0, duration = Inf),
            QuarantinedStartProbe(starts, moved, seen, true),
        ]
    )
    for seed in 1:30
        empty!(starts)
        simulate(model; n_initial = 2, max_time = 8.0, rng = StableRNG(seed))
    end
    @test seen[] > 0
    @test moved[] == 0
end

@testset "A flag from tracing back isolates the infector" begin
    flag_delay, own_delay = 0.5, 3.0
    model = ModelSpec(
        HomogeneousProcess(transmission_rate = 1.0, population_size = 30);
        attributes = clinical_presentation(incubation_period = 0.2),
        progression = [
            Transition(:recovered; from = :infection, delay = 6.0, terminal = true),
        ],
        interventions = [
            SourceTracing(OnSymptomOnset(), 1.0, 0.1, FlagOnly(delay = flag_delay)),
            Isolation(delay = own_delay, duration = Inf),
        ]
    )
    due_through_flag = 0
    for seed in 1:40
        state = simulate(model; n_initial = 2, max_time = 8.0, rng = StableRNG(seed))
        for person in individuals(state)
            is_infected(person) || continue
            flagged = EpiBranch.traced_isolation_time(person)
            onset = onset_time(person)
            (isfinite(flagged) && !isnan(onset)) || continue
            due = max(onset, flagged) + flag_delay
            due < onset + own_delay || continue
            due_through_flag += 1
            @test isolation_time(person) <= due + 1.0e-9
        end
    end
    @test due_through_flag > 100
end

@testset "Tracing that waits for an isolation follows it when a flag moves it earlier" begin
    # `FlagOnly` tracing back flags the infector, whose isolation moves
    # earlier. Its contacts are traced under `OnIsolation` from that isolation.
    trace_delay = 0.1
    model = ModelSpec(
        HomogeneousProcess(transmission_rate = 1.0, population_size = 40);
        attributes = clinical_presentation(incubation_period = 0.2),
        progression = [
            Transition(:recovered; from = :infection, delay = 6.0, terminal = true),
        ],
        interventions = [
            SourceTracing(OnSymptomOnset(), 1.0, 0.1, FlagOnly(delay = 0.5)),
            ContactTracing(OnIsolation(), 1.0, trace_delay, RecordOnly()),
            Isolation(delay = 3.0, duration = Inf),
        ]
    )
    checked = 0
    late = 0
    for seed in 1:60
        state = simulate(model; n_initial = 2, max_time = 12.0, rng = StableRNG(seed))
        people = individuals(state)
        for person in people
            is_infected(person) || continue
            1 <= person.parent_id <= length(people) || continue
            infector = people[person.parent_id]
            isfinite(isolation_time(infector)) || continue
            infector.id in get(person.state, :tracers, Int[]) || continue
            # A contact is not sought before it exists.
            due = max(isolation_time(infector), person.infection_time) + trace_delay
            checked += 1
            late += person.state[:trace_time] > due + 1.0e-9
        end
    end
    @test checked > 100
    @test late == 0
end
