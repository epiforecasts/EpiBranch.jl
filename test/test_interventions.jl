using ForwardDiff

# A dose prerequisite written outside the package: met by either of two doses.
struct _EitherDose
    first::Symbol
    second::Symbol
end
EpiBranch.has_required_dose(r::_EitherDose, ind, t) =
    EpiBranch.has_required_dose(r.first, ind, t) ||
    EpiBranch.has_required_dose(r.second, ind, t)
EpiBranch.required_dose_labels(r::_EitherDose) = (r.first, r.second)

struct _CaseSensitivity end
(::_CaseSensitivity)(rng, ind) = isodd(ind.id) ? 1.0 : 0.0
struct _PolicyEnabled
    enabled::Bool
end
(p::_PolicyEnabled)(state) = p.enabled

# A `Scheduled` trigger written outside the package, declaring nothing: used
# to check `trigger_can_lapse`'s conservative default.
struct _AlwaysOpenTrigger <: EpiBranch.AbstractTrigger end
EpiBranch.is_triggered!(::_AlwaysOpenTrigger, state) = true

# A trigger reading a population characteristic rather than a transition.
struct _AgeTrigger <: EpiBranch.AbstractTrigger end
EpiBranch.is_triggered!(::_AgeTrigger, state) = true
EpiBranch.required_fields(::_AgeTrigger) = [:age]

# An isolation eligibility that records a detection arriving after the case's
# outcome, which the default declines.
struct _DetectAfterOutcome <: EpiBranch.IsolationEligibility end
EpiBranch.is_eligible_for_isolation(::_DetectAfterOutcome, ind, state) =
    !is_asymptomatic(ind)
EpiBranch.records_isolation(::_DetectAfterOutcome, ind, state, t) = true

@testset "Callable isolation and scheduling parameters" begin
    for enabled in (false, true)
        iso = Isolation(
            delay = Dirac(1.0),
            test_sensitivity = _CaseSensitivity(), duration = Inf
        )
        model = ModelSpec(
            BranchingProcess(Poisson(0.0), Exponential(5.0));
            attributes = clinical_presentation(incubation_period = Dirac(2.0)),
            interventions = [Scheduled(iso, _PolicyEnabled(enabled))]
        )
        state = simulate(model; n_initial = 4, rng = StableRNG(7))
        @test all(
            is_isolated(ind) == (enabled && isodd(ind.id))
                for ind in individuals(state)
        )
    end
end

# A minimal intervention that overrides nothing, used to check the protocol's
# defaults are inert.
struct _NoTraceIntervention <: AbstractIntervention end

# A distribution that draws and evaluates but reports no support.
struct _UnboundedDelay <: ContinuousUnivariateDistribution end
Base.rand(::AbstractRNG, ::_UnboundedDelay) = 30.0
Distributions.logpdf(::_UnboundedDelay, ::Real) = 0.0

@testset "Interventions" begin
    clinical = clinical_presentation(
        incubation_period = LogNormal(1.5, 0.5),
        prob_asymptomatic = 0.0
    )

    @testset "Isolation reduces transmission" begin
        rng1 = StableRNG(42)
        results_no_iso = simulate(
            ModelSpec(BranchingProcess(Poisson(3.0), Exponential(5.0)); attributes = clinical),
            100; max_cases = 200, rng = rng1
        )

        rng2 = StableRNG(42)
        iso = Isolation(delay = Exponential(2.0), duration = Inf)
        results_iso = simulate(
            ModelSpec(
                BranchingProcess(Poisson(3.0), Exponential(5.0));
                interventions = [iso], attributes = clinical
            ),
            100; max_cases = 200, rng = rng2
        )

        ext_no_iso = count(s -> s.extinct, results_no_iso)
        ext_iso = count(s -> s.extinct, results_iso)
        @test ext_iso >= ext_no_iso
    end

    @testset "Contact tracing marks individuals as traced" begin
        rng = StableRNG(101)
        iso = Isolation(delay = Exponential(1.0), duration = Inf)
        ct = ContactTracing(
            probability = 1.0, delay = Exponential(1.0),
            action = Quarantine(duration = Inf)
        )

        state = simulate(
            ModelSpec(
                BranchingProcess(Poisson(2.0), Exponential(5.0));
                interventions = [iso, ct], attributes = clinical
            );
            max_cases = 50, rng = rng
        )

        n_traced = count(is_traced, individuals(state))
        n_with_isolated_parent = count(individuals(state)) do ind
            ind.parent_id == 0 && return false
            parent_idx = findfirst(i -> i.id == ind.parent_id, individuals(state))
            parent_idx === nothing && return false
            parent = individuals(state)[parent_idx]
            is_isolated(parent) && !is_asymptomatic(parent)
        end
        if n_with_isolated_parent > 0
            @test n_traced > 0
        end
    end

    @testset "Scheduled start_time respected" begin
        rng = StableRNG(200)
        iso = Scheduled(Isolation(delay = Exponential(1.0), duration = Inf); start_time = 1000.0)

        state = simulate(
            ModelSpec(
                BranchingProcess(Poisson(2.0), Exponential(5.0));
                interventions = [iso], attributes = clinical
            );
            max_cases = 50, rng = rng
        )

        @test all(ind -> ind.infection_time < 1000.0, filter(is_infected, individuals(state)))
    end

    @testset "FlagOnly records no traced isolation for an asymptomatic contact" begin
        rng = StableRNG(1)
        asymptomatic = Individual(id = 1, infection_time = 1.0)
        asymptomatic.state[:asymptomatic] = true
        asymptomatic.state[:onset_time] = NaN
        EpiBranch.apply_trace!(FlagOnly(), asymptomatic, nothing, 2.0, rng)
        @test is_traced(asymptomatic)
        @test !haskey(asymptomatic.state, :_traced_isolation_time)

        # An onset not yet known is recorded at the trace time.
        pending = Individual(id = 2, infection_time = 1.0)
        EpiBranch.apply_trace!(FlagOnly(), pending, nothing, 2.0, rng)
        @test pending.state[:_traced_isolation_time] == 2.0

        # A later trace by another infector keeps the earlier time.
        EpiBranch.apply_trace!(FlagOnly(), pending, nothing, 4.0, rng)
        @test pending.state[:_traced_isolation_time] == 2.0
        EpiBranch.apply_trace!(FlagOnly(), pending, nothing, 1.5, rng)
        @test pending.state[:_traced_isolation_time] == 1.5
    end

    @testset "RecordOnly records the trace without changing the outbreak" begin
        rng = StableRNG(1)
        contact = Individual(id = 1, infection_time = 1.0)
        EpiBranch.apply_trace!(RecordOnly(), contact, nothing, 2.0, rng)
        @test is_traced(contact)
        @test !haskey(contact.state, :_traced_isolation_time)
        @test !contact.state[:quarantined]

        ivs = Any[
            Isolation(; delay = 5.0, duration = Inf),
            ContactTracing(OnIsolation(), 1.0, 0.0, RecordOnly()),
        ]
        model = ModelSpec(
            BranchingProcess(Poisson(1.5), Gamma(4, 1.5));
            attributes = [clinical_presentation(incubation_period = Gamma(4, 1.0))],
            interventions = ivs
        )
        state = simulate(
            model; n_initial = 5, max_cases = 2000, max_time = 60.0, rng = StableRNG(1)
        )
        traced = filter(is_traced, filter(is_infected, individuals(state)))
        @test !isempty(traced)
        delays = [
            p.state[:isolation_time] - p.state[:onset_time]
                for p in traced if isfinite(get(p.state, :isolation_time, Inf))
        ]
        @test !isempty(delays)
        @test all(d -> d ≈ 5.0, delays)
    end

    @testset "reset!(Isolation) leaves another intervention's isolation intact" begin
        # `:isolated`/`:isolation_time` are shared: ContactTracing's Quarantine
        # writes them directly. A Scheduled(Isolation) resetting a pre-start
        # isolation must not un-quarantine a contact Isolation never touched.
        iso = Isolation(delay = Exponential(1.0), duration = Inf)

        # Isolation set by another intervention (no provenance marker).
        traced = Individual(id = 1)
        set_isolated!(traced, 3.0; release_time = Inf)
        @test is_isolated(traced)
        EpiBranch.reset!(iso, traced)
        @test is_isolated(traced)               # preserved
        @test isolation_time(traced) == 3.0

        # An isolation Isolation itself set (named by its own handle) is still
        # reset.
        own = Individual(id = 2)
        handle = EpiBranch._set_isolated!(own, 3.0; release_time = Inf)
        own.state[:_isolation_handle] = handle
        EpiBranch.reset!(iso, own)
        @test !is_isolated(own)
    end

    @testset "reset!(ContactTracing) leaves another intervention's isolation intact" begin
        # The mirror image of the `Isolation` test above: a case isolated by
        # `Isolation`, never quarantined by tracing, must keep that isolation
        # once a `Scheduled` tracing that has not started resets it.
        ct = ContactTracing(
            probability = 1.0, delay = Exponential(1.0),
            action = Quarantine(duration = Inf)
        )

        untraced = Individual(id = 1)
        set_isolated!(untraced, 3.0; release_time = Inf)
        @test is_isolated(untraced)
        EpiBranch.reset!(ct, untraced)
        @test is_isolated(untraced)
        @test isolation_time(untraced) == 3.0

        # A contact that tracing itself quarantined (marked) is still reset,
        # and is restored to whatever isolation stood before the quarantine
        # rather than being cleared outright.
        rng = StableRNG(1)
        nothing_before = Individual(id = 2)
        EpiBranch.apply_trace!(Quarantine(duration = Inf), nothing_before, nothing, 5.0, rng)
        @test is_isolated(nothing_before)
        EpiBranch.reset!(ct, nothing_before)
        @test !is_isolated(nothing_before)
        @test !EpiBranch._isolation_in_force(nothing_before)

        standing_before = Individual(id = 3)
        set_isolated!(standing_before, 1.0; release_time = 2.0)
        EpiBranch.apply_trace!(Quarantine(duration = Inf), standing_before, nothing, 5.0, rng)
        EpiBranch.reset!(ct, standing_before)
        @test isolation_time(standing_before) == 1.0
        @test isolation_release_time(standing_before) == 2.0
        @test is_isolated(standing_before)
    end

    @testset "Continuous-time tracing hooks" begin
        # The hooks the Sellke models call. Exercised here directly because the
        # only processes that drive them live in the companion packages, so the
        # core suite would otherwise never touch this code.
        ct = ContactTracing(TraceEveryone(), 1.0, Exponential(0.5), Quarantine(duration = Inf))
        iso = Isolation(delay = Exponential(1.0), duration = Inf)

        # Only interventions that trace declare themselves, so the race can skip
        # gathering contacts entirely when nothing needs them.
        @test EpiBranch.traces_contacts(ct)
        @test !EpiBranch.traces_contacts(iso)
        @test EpiBranch.traces_contacts(Scheduled(ct; start_time = 5.0))
        @test !EpiBranch.traces_contacts(Scheduled(iso; start_time = 5.0))

        # Models declare whether they can name a case's contacts at all.
        @test EpiBranch.supplies_contacts(BranchingProcess(Poisson(1.0)))
        @test EpiBranch.supplies_contacts(
            HomogeneousProcess(transmission_rate = 1.0, population_size = 10)
        )

        state = empty_state(; rng = StableRNG(1))
        function pair()
            infector = Individual(id = 1)
            infector.state[:infected] = true
            infector.state[:onset_time] = 1.0
            set_isolated!(infector, 2.0; release_time = Inf)
            contact = Individual(id = 2)
            EpiBranch.initialise_individual!(ct, contact, state)
            return infector, contact
        end

        # The bare intervention traces the contacts it is handed.
        infector, contact = pair()
        EpiBranch.trace_contacts!(ct, state, infector, [contact])
        @test is_traced(contact)
        @test is_quarantined(contact)
        @test contact.state[:traced_by] == infector.id

        # A case never traces itself, even when handed to itself.
        solo, _ = pair()
        EpiBranch.trace_contacts!(ct, state, solo, [solo])
        @test !is_traced(solo)

        # Scheduled delegates when active and stays out of the way when not.
        infector, contact = pair()
        EpiBranch.trace_contacts!(
            Scheduled(ct; start_time = 0.0), state, infector,
            [contact]
        )
        @test is_traced(contact)

        infector, contact = pair()
        state.max_infection_time = 0.0
        EpiBranch.trace_contacts!(
            Scheduled(ct; start_time = 100.0), state, infector,
            [contact]
        )
        @test !is_traced(contact)

        # A quarantined contact reports its quarantine as the time it leaves
        # onward transmission; an untraced one contributes no removal. The time
        # comes from the quarantine's own record, as `apply_trace!` writes it.
        traced = Individual(id = 3)
        traced.state[:quarantined] = true
        set_isolated!(traced, 4.0; release_time = Inf)
        EpiBranch.record_removal!(
            traced, 4.0, Inf; key = EpiBranch.QUARANTINE_STRETCHES_KEY
        )
        @test EpiBranch.infectious_removal_time(ct, traced) == 4.0
        @test EpiBranch.infectious_removal_time(ct, Individual(id = 4)) == Inf

        # A contact on a route that opens later is traced no earlier than the
        # route opens, directly or through Scheduled; an earlier bound leaves
        # the case's own trace time alone.
        infector, contact = pair()
        EpiBranch.trace_contacts!(ct, state, infector, [contact], [50.0])
        @test is_quarantined(contact)
        # the trace delay runs from when the contact could first be reached
        @test isolation_time(contact) > 50.0
        infector, contact = pair()
        EpiBranch.trace_contacts!(
            Scheduled(ct; start_time = 0.0), state, infector,
            [contact], [50.0]
        )
        @test isolation_time(contact) >= 50.0
        infector, early = pair()
        EpiBranch.trace_contacts!(ct, state, infector, [early], [-Inf])
        @test isolation_time(early) < 50.0

        # Defaults are inert, so an intervention that does not trace costs
        # nothing on the continuous-time path, with or without trace bounds.
        @test !EpiBranch.traces_contacts(_NoTraceIntervention())
        @test EpiBranch.trace_contacts!(
            _NoTraceIntervention(), state, Individual(id = 5), Individual[]
        ) === nothing
        @test EpiBranch.trace_contacts!(
            _NoTraceIntervention(), state, Individual(id = 5), Individual[],
            Float64[]
        ) === nothing
    end

    @testset "The race's tracing walk grows a ring through uninfected contacts" begin
        # The structure-driven processes that call this walk live in the
        # companion packages, so it is driven directly here on a path graph
        # 1-2-3-4 in which only node 1 is a case.
        function walk(
                depth; timed = false, wrap = identity, delay = Dirac(0.0), clock = nothing,
                infected_before = Int[], n = 4
            )
            ct = wrap(ContactTracing(TraceEveryone(), 1.0, delay, Quarantine(duration = Inf); depth))
            state = empty_state(; rng = StableRNG(1))
            EpiBranch.add_individuals!(state, n, [ct])
            clock === nothing || (state.max_infection_time = clock)
            case = individuals(state)[1]
            case.state[:infected] = true
            case.infection_time = 0.0
            set_isolated!(case, 2.0; release_time = Inf)
            # A neighbour already settled before this case, as a node infected
            # earlier on a persistent network would be: its own infection is
            # final, but the walk still reaches it and grows past it.
            for id in infected_before
                individuals(state)[id].state[:infected] = true
            end
            neighbours = [
                filter(j -> 1 <= j <= n, [i - 1, i + 1]) for i in 1:n
            ]
            # Node 3 cannot be reached before time 50, as on a route that
            # opens late.
            opens = Dict(3 => 50.0)
            contacts = timed ?
                (i, st) -> ((j, get(opens, j, -Inf)) for j in neighbours[i]) :
                (i, st) -> neighbours[i]
            pos = Dict(i => i for i in 1:n)
            reached = EpiBranch._trace_from!(state, case, [ct], contacts, pos)
            return individuals(state), reached
        end

        inds, reached = walk(3)
        @test all(is_traced, inds[2:4])
        @test [inds[i].state[:_ring_remaining] for i in 2:4] == [2, 1, 0]
        @test [inds[i].state[:traced_by] for i in 2:4] == [1, 2, 3]
        @test [inds[i].state[:trace_origin] for i in 2:4] == [1, 1, 1]
        @test !any(is_infected, inds[2:4])
        # The walk reports who it reached, which is what the action layer is
        # offered: a ring past the case's own neighbours included.
        @test reached == Set([2, 3, 4])

        # Two detected cases whose walks share a member: a person only the
        # later walk reaches takes the case of that walk as origin, even when it
        # passes through a member whose own kept trace is from the earlier
        # walk. Edges 1-2, 2-3, 3-4, 4-5 and 4-6; cases 1 and 5, with 1
        # detected first. The walk from 1 stops at 4, which the walk from 5
        # reaches with budget to spare and grows from.
        let ct = ContactTracing(TraceEveryone(), 1.0, Dirac(0.0), Quarantine(duration = Inf); depth = 3)
            state = empty_state(; rng = StableRNG(1))
            EpiBranch.add_individuals!(state, 6, [ct])
            inds = individuals(state)
            for (id, t) in ((1, 1.0), (5, 5.0))
                inds[id].state[:infected] = true
                inds[id].infection_time = 0.0
                set_isolated!(inds[id], t; release_time = Inf)
            end
            adj = Dict(1 => [2], 2 => [1, 3], 3 => [2, 4], 4 => [3, 5, 6], 5 => [4], 6 => [4])
            contacts = (i, st) -> adj[i]
            pos = Dict(i => i for i in 1:6)
            EpiBranch._trace_from!(state, inds[1], [ct], contacts, pos)
            EpiBranch._trace_from!(state, inds[5], [ct], contacts, pos)
            @test inds[4].state[:trace_origin] == 1
            @test inds[6].state[:trace_origin] == 5
        end

        # The ring stops at its radius.
        inds, reached = walk(2)
        @test is_traced(inds[3])
        @test !is_traced(inds[4])
        @test reached == Set([2, 3])

        # A neighbour already infected before this case settles — as it would
        # be on a network or a household, where the same adjacency is shared
        # by more than one case — is traced and grows the ring past it all the
        # same, rather than being skipped as already settled.
        inds, reached = walk(3; infected_before = [2])
        @test all(is_traced, inds[2:4])
        @test reached == Set([2, 3, 4])

        # An infected, eligible neighbour reached by propagation is not a
        # fresh seed: it must spend down the ring's existing budget rather
        # than restart it, so the ring still stops at its configured radius
        # even though it passes through an infected member partway there.
        inds, reached = walk(2; infected_before = [2], n = 5)
        @test reached == Set([2, 3])
        @test inds[2].state[:_ring_remaining] == 1
        @test inds[3].state[:_ring_remaining] == 0
        @test !is_traced(inds[4])

        # A contact reached late on its route is traced no earlier than that,
        # and the ring past it is timed from its trace.
        inds, _ = walk(3; timed = true)
        @test isolation_time(inds[2]) == 2.0
        @test isolation_time(inds[3]) == 50.0
        @test isolation_time(inds[4]) == 50.0

        # A schedule gates the walk: inside its window the ring grows as it
        # ever did, and outside it nothing is kept active, so the frontier
        # stops at the case's own contacts.
        inds, reached = walk(3; wrap = ct -> Scheduled(ct; start_time = 0.0))
        @test all(is_traced, inds[2:4])
        @test reached == Set([2, 3, 4])
        inds, reached = walk(3; wrap = ct -> Scheduled(ct; start_time = 1000.0))
        @test !any(is_traced, inds[2:4])
        # The case's own contacts were still offered; nothing beyond them was,
        # because an inactive schedule keeps nobody active.
        @test reached == Set([2])

        # `ContactTracing` declares its own `intervention_time`, so the
        # schedule above is time-aware: the root case's clock sits before the
        # start, but its contact's own trace time, pushed out by the delay,
        # falls inside the window and sticks, and the ring grows past it as
        # it would have had the schedule been active all along.
        inds, reached = walk(
            3; wrap = ct -> Scheduled(ct; start_time = 10.0),
            delay = Dirac(20.0), clock = 5.0
        )
        @test all(is_traced, inds[2:4])
        @test reached == Set([2, 3, 4])
    end

    @testset "Scheduled resetting a ring member lets a later trace grow the ring" begin
        # A ring member that has already grown the ring, and whose trace a
        # `Scheduled` start time then undoes, must behave as never traced: a
        # later trace that the schedule keeps grows the ring through it again.
        ct = ContactTracing(OnIsolation(), 1.0, Dirac(0.0), Quarantine(duration = Inf); depth = 2)
        sched = Scheduled(ct; start_time = 10.0)
        state = empty_state(; rng = StableRNG(1))
        state.max_infection_time = 20.0
        function case(id, isolated_at)
            ind = Individual(id = id)
            EpiBranch.initialise_individual!(ct, ind, state)
            ind.state[:infected] = true
            set_isolated!(ind, isolated_at; release_time = Inf)
            return ind
        end
        function contact(id)
            ind = Individual(id = id)
            EpiBranch.initialise_individual!(ct, ind, state)
            ind.state[:infected] = false
            return ind
        end
        member, first_out, second_out = contact(10), contact(11), contact(12)

        # Traced after the start, so kept, and grows the ring.
        EpiBranch.trace_contacts!(sched, state, case(1, 12.0), [member])
        EpiBranch.trace_contacts!(sched, state, member, [first_out])
        @test is_traced(first_out)
        @test member.state[:_ring_propagated]

        # A second case traces the member earlier, before the start: the
        # schedule undoes the trace altogether.
        EpiBranch.trace_contacts!(sched, state, case(2, 5.0), [member])
        @test !is_traced(member)
        @test !haskey(member.state, :_ring_remaining)
        @test !haskey(member.state, :_ring_propagated)

        # A third case traces it after the start, and the ring grows through
        # it once more.
        EpiBranch.trace_contacts!(sched, state, case(3, 15.0), [member])
        @test is_traced(member)
        EpiBranch.trace_contacts!(sched, state, member, [second_out])
        @test is_traced(second_out)
    end

    @testset "Isolation layers onset-based isolation over a standing quarantine" begin
        # A quarantine written by ContactTracing leaves `:isolated` set before
        # Isolation resolves the individual. That is the ordering the
        # continuous-time models produce, where a contact is traced when its
        # infector settles rather than when it settles itself. Isolation from
        # onset must still apply on top of the quarantine, whichever started
        # first: overlapping it where the two windows meet, and adding a
        # separate removal where a short or already-lapsed quarantine ends
        # before onset.
        iso = Isolation(delay = Exponential(1.0e-9), duration = Inf)
        state = empty_state(; rng = StableRNG(1))

        # Quarantined late, but onset was early: the self-reported time wins.
        late = Individual(id = 1)
        late.state[:onset_time] = 2.0
        late.state[:test_positive] = true
        set_isolated!(late, 50.0; release_time = Inf)
        EpiBranch.resolve_individual!(iso, late, state)
        @test isolation_time(late) ≈ 2.0 atol = 1.0e-6
        @test haskey(late.state, :_isolation_handle)

        # Quarantined early with no release: onset falls inside the standing
        # quarantine, so the two merge into the same open-ended removal.
        early = Individual(id = 2)
        early.state[:onset_time] = 40.0
        early.state[:test_positive] = true
        set_isolated!(early, 1.0; release_time = Inf)
        EpiBranch.resolve_individual!(iso, early, state)
        @test isolation_time(early) == 1.0
        @test haskey(early.state, :_isolation_handle)

        # A short quarantine that ends before onset: isolation from onset is
        # its own separate removal after the lapsed one, rather than being
        # folded into it or blocked by it.
        lapsed = Individual(id = 4)
        lapsed.state[:onset_time] = 40.0
        lapsed.state[:test_positive] = true
        set_isolated!(lapsed, 1.0; release_time = 3.0)
        EpiBranch.resolve_individual!(iso, lapsed, state)
        @test isolation_time(lapsed) ≈ 40.0 atol = 1.0e-6
        @test isolation_release_time(lapsed) == Inf
        @test EpiBranch.removal_stretches(lapsed) == [(1.0, 3.0)]
        stretch = only(EpiBranch.removal_stretches(lapsed, EpiBranch.ISOLATION_STRETCHES_KEY))
        @test stretch[1] ≈ 40.0 atol = 1.0e-6
        @test stretch[2] == Inf

        # A test-negative quarantined contact has no self-reporting pathway,
        # so the quarantine stands.
        negative = Individual(id = 3)
        negative.state[:onset_time] = 2.0
        negative.state[:test_positive] = false
        set_isolated!(negative, 50.0; release_time = Inf)
        EpiBranch.resolve_individual!(iso, negative, state)
        @test isolation_time(negative) == 50.0
    end

    @testset "Scheduled and CapacityConstrained judge Isolation's own start" begin
        state = empty_state(; rng = StableRNG(1))
        iso = Isolation(delay = Dirac(3.0), duration = Inf)
        function quarantined()
            ind = Individual(id = 1)
            ind.state[:onset_time] = 8.0
            ind.state[:test_positive] = true
            set_isolated!(ind, 5.0; release_time = 19.0)
            return ind
        end

        # The quarantine began before the schedule and the isolation (day 11)
        # falls inside it. The isolation is recorded separately from the
        # quarantine.
        plain = quarantined()
        EpiBranch.resolve_individual!(iso, plain, state)
        @test intervention_time(iso, plain) == 11.0
        @test EpiBranch.removal_stretches(plain) == [(5.0, 19.0)]
        @test EpiBranch.removal_stretches(plain, EpiBranch.ISOLATION_STRETCHES_KEY) ==
            [(11.0, Inf)]

        ind = quarantined()
        EpiBranch.resolve_individual!(Scheduled(iso; start_time = 10.0), ind, state)
        @test EpiBranch.removal_stretches(ind) == [(5.0, 19.0)]
        @test EpiBranch.removal_stretches(ind, EpiBranch.ISOLATION_STRETCHES_KEY) ==
            [(11.0, Inf)]
        @test isolation_release_time(ind) == Inf

        # An isolation before the window is undone, leaving the quarantine.
        early = quarantined()
        EpiBranch.resolve_individual!(Scheduled(iso; start_time = 12.0), early, state)
        @test EpiBranch.removal_stretches(early) == [(5.0, 19.0)]
        @test isempty(EpiBranch.removal_stretches(early, :_isolation_stretches))

        # Capacity charges the isolation to the date it started.
        @test EpiBranch.capacity_time_key(iso) == :_isolation_start
        @test !haskey(quarantined().state, :_isolation_start)
        @test plain.state[:_isolation_start] == 11.0
    end

    @testset "An eligibility can record a detection after the outcome" begin
        # The eligibility decides: a policy that wants post-mortem detection,
        # as an Ebola death found at burial does, overrides
        # `records_isolation`. The default declines such a time.
        iso_default = Isolation(delay = Dirac(5.0), duration = Inf)
        iso_late = Isolation(
            delay = Dirac(5.0), eligibility = _DetectAfterOutcome(), duration = Inf
        )
        state = empty_state(; rng = StableRNG(31))
        function after_outcome(iso)
            ind = Individual(id = 1)
            ind.state[:onset_time] = 1.0
            ind.state[:test_positive] = true
            ind.state[:outcome_time] = 2.0
            EpiBranch.resolve_individual!(iso, ind, state)
            return ind
        end

        unrecorded = after_outcome(iso_default)
        @test !is_isolated(unrecorded)
        @test isolation_time(unrecorded) ≈ 6.0 atol = 1.0e-6
        recorded = after_outcome(iso_late)
        @test is_isolated(recorded)
        @test isolation_time(recorded) ≈ 6.0 atol = 1.0e-6

        # The same choice applies to the self-report that revises a standing
        # quarantine, so one override covers both pathways.
        function quarantined(iso)
            ind = Individual(id = 2)
            ind.state[:onset_time] = 1.0
            ind.state[:test_positive] = true
            ind.state[:outcome_time] = 2.0
            set_isolated!(ind, 20.0; release_time = Inf)
            EpiBranch.resolve_individual!(iso, ind, state)
            return ind
        end
        @test !is_isolated(quarantined(iso_default))
        @test isolation_time(quarantined(iso_default)) ≈ 6.0 atol = 1.0e-6
        @test is_isolated(quarantined(iso_late))
        @test isolation_time(quarantined(iso_late)) ≈ 6.0 atol = 1.0e-6
    end

    @testset "Isolation does not record a case as isolated after its outcome" begin
        # An isolation time at or after `:outcome_time` (the case's recovery,
        # death, or other terminal transition) still removes the case from
        # transmission, but a self-report or trace reaching a case that has
        # already recovered or died is not a detection.
        iso = Isolation(delay = Dirac(5.0), duration = Inf)
        state = empty_state(; rng = StableRNG(1))

        # Self-reported pathway: onset at 1.0 + delay 5.0 = 6.0, after the
        # case recovered at 2.0.
        recovered_before_test = Individual(id = 1)
        recovered_before_test.state[:onset_time] = 1.0
        recovered_before_test.state[:test_positive] = true
        recovered_before_test.state[:outcome_time] = 2.0
        EpiBranch.resolve_individual!(iso, recovered_before_test, state)
        @test !is_isolated(recovered_before_test)
        @test isolation_time(recovered_before_test) ≈ 6.0 atol = 1.0e-6

        # Traced pathway: the same bound applies regardless of which pathway
        # produces the isolation time.
        recovered_before_trace = Individual(id = 2)
        recovered_before_trace.state[:onset_time] = 1.0
        recovered_before_trace.state[:test_positive] = false
        recovered_before_trace.state[:_traced_isolation_time] = 6.0
        recovered_before_trace.state[:outcome_time] = 2.0
        EpiBranch.resolve_individual!(iso, recovered_before_trace, state)
        @test !is_isolated(recovered_before_trace)
        @test isolation_time(recovered_before_trace) ≈ 6.0 atol = 1.0e-6

        # An isolation time before the outcome is unaffected.
        recovered_after = Individual(id = 3)
        recovered_after.state[:onset_time] = 1.0
        recovered_after.state[:test_positive] = true
        recovered_after.state[:outcome_time] = 10.0
        EpiBranch.resolve_individual!(iso, recovered_after, state)
        @test is_isolated(recovered_after)
        @test isolation_time(recovered_after) ≈ 6.0 atol = 1.0e-6

        # An already-isolated (quarantined) individual whose self-report
        # comes earlier but after the outcome is removed at the self-report,
        # unrecorded, and a Scheduled reset restores the quarantine.
        quarantined = Individual(id = 4)
        quarantined.state[:onset_time] = 1.0
        quarantined.state[:test_positive] = true
        quarantined.state[:outcome_time] = 2.0
        set_isolated!(quarantined, 50.0; release_time = Inf)
        EpiBranch.resolve_individual!(iso, quarantined, state)
        @test isolation_time(quarantined) ≈ 6.0 atol = 1.0e-6
        @test !is_isolated(quarantined)
        EpiBranch.reset!(iso, quarantined)
        @test isolation_time(quarantined) == 50.0
        @test is_isolated(quarantined)
    end

    @testset "End-to-end: isolation does not follow recovery" begin
        # Reproduces the reported case: onset at 1.0, recovery a day later,
        # and a self-reported isolation delay long enough to fall after it.
        model = ModelSpec(
            BranchingProcess(Poisson(0.0), Exponential(1.0e9));
            attributes = clinical_presentation(incubation_period = Dirac(1.0)),
            progression = [Transition(:recovered; from = :onset, delay = 1.0, terminal = true)],
            interventions = [Isolation(delay = Dirac(5.0), duration = Inf)]
        )
        state = simulate(model; n_initial = 1, rng = StableRNG(1))
        ind = only(individuals(state))
        @test ind.state[:recovered_time] == 2.0
        @test !is_isolated(ind)
        @test isolation_time(ind) == 6.0
    end

    @testset "An unrecorded isolation still removes the case as before" begin
        # Every case is test-positive, so each one is removed, including those
        # isolating after their outcome. Only the detection record may differ.
        removed(s) = count(i -> isfinite(isolation_time(i)), individuals(s))
        configs = (
            (Recovery(delay = Gamma(2.0, 3.0)), 7),
            (Death(delay = 0.0, probability = 1.0), 11),
        )
        for (outcome, seed) in configs
            model = ModelSpec(
                BranchingProcess(Poisson(2.0), Gamma(2.0, 3.0));
                attributes = clinical_presentation(incubation_period = LogNormal(1.6, 0.4)),
                progression = [outcome],
                interventions = [Isolation(delay = Exponential(2.0), duration = Inf)]
            )
            results = simulate(model, 10; max_cases = 100, rng = StableRNG(seed))
            cases = [s.cumulative_cases for s in results]
            @test any(>(1), cases)
            @test [removed(s) for s in results] == cases
            @test sum(s -> count(is_isolated, individuals(s)), results) < sum(cases)
        end
    end

    @testset "Isolation after death still cuts the funeral route" begin
        history = [
            Transition(:infectious, from = :infection, delay = 0.0),
            Transition(:died, from = :onset, delay = 1.0, terminal = true),
            Transition(:buried, from = :died, delay = 5.0),
        ]
        community = Infectiousness(
            Poisson(0.5); from = :infectious,
            until = (:died,), kernel = Exponential(1.0)
        )
        funeral = Infectiousness(
            Poisson(3.0); from = :died,
            until = (:buried,), kernel = Uniform(0.0, 5.0)
        )
        function funeral_cases(interventions)
            model = ModelSpec(
                BranchingProcess(community, funeral); progression = history,
                attributes = clinical_presentation(incubation_period = Dirac(2.0)),
                interventions = interventions
            )
            s = simulate(model; n_initial = 5, max_cases = 200, rng = StableRNG(3))
            kids = filter(individuals(s)) do ind
                (ind.parent_id == 0 || !is_infected(ind)) && return false
                p = individuals(s)[ind.parent_id]
                ind.infection_time >= get(p.state, :died_time, Inf)
            end
            return s, kids
        end

        _, uncontrolled = funeral_cases(AbstractIntervention[])
        # Isolation two days after death, during the funeral window.
        s, controlled = funeral_cases([Isolation(delay = Dirac(3.0), duration = Inf)])
        @test length(controlled) < length(uncontrolled)
        for ind in controlled
            @test ind.infection_time < isolation_time(individuals(s)[ind.parent_id])
        end
        # The removal is in force, but no isolation after death is a detection.
        @test any(i -> isfinite(isolation_time(i)), individuals(s))
        @test !any(is_isolated, individuals(s))
    end

    @testset "An unrecorded isolation is not a detection" begin
        # Every isolation falls after the case's death at onset, so none is
        # recorded: isolation-triggered tracing never starts and the line list
        # reports no isolation. Recording post-mortem detection restores both.
        function run(eligibility)
            model = ModelSpec(
                BranchingProcess(Poisson(3.0), Exponential(5.0));
                attributes = clinical_presentation(incubation_period = Dirac(1.0)),
                progression = [Death(delay = 0.0, probability = 1.0)],
                interventions = [
                    Isolation(delay = Dirac(2.0), eligibility = eligibility, duration = Inf),
                    ContactTracing(OnIsolation(), 1.0, Dirac(0.5), Quarantine(duration = Inf)),
                ]
            )
            return simulate(model; n_initial = 3, max_cases = 50, rng = StableRNG(5))
        end

        s = run(SymptomaticOnly())
        @test any(i -> isfinite(isolation_time(i)), individuals(s))
        @test !any(is_isolated, individuals(s))
        @test !any(is_traced, individuals(s))
        df = linelist(s)
        @test !any(df.isolated)
        @test !hasproperty(df, :date_isolation) || all(ismissing, df.date_isolation)
        @test !hasproperty(df, :_isolation_unrecorded)

        s_late = run(_DetectAfterOutcome())
        @test any(is_traced, individuals(s_late))
        df_late = linelist(s_late)
        @test any(df_late.isolated)
        @test any(!ismissing, df_late.date_isolation)
    end

    @testset "A later quarantine leaves an unrecorded isolation unrecorded" begin
        function unrecorded_isolation()
            ind = Individual(id = 1)
            set_isolated!(ind, 6.0; release_time = Inf, unrecorded = true)
            return ind
        end
        rng = StableRNG(1)

        later = unrecorded_isolation()
        EpiBranch.apply_trace!(Quarantine(duration = Inf), later, nothing, 8.0, rng)
        @test isolation_time(later) == 6.0
        @test !is_isolated(later)

        earlier = unrecorded_isolation()
        EpiBranch.apply_trace!(Quarantine(duration = Inf), earlier, nothing, 4.0, rng)
        @test isolation_time(earlier) == 4.0
        @test is_isolated(earlier)
    end

    @testset "Two overlapping removals layer into the interval covering both" begin
        # Where the two meet, one pair of times holds both, and neither release
        # can be dropped by the other winning the start.
        rng = StableRNG(1)

        # The trace starts earlier and ends inside the standing removal, so the
        # standing release is the one still in force.
        earlier_start = Individual(id = 1)
        set_isolated!(earlier_start, 10.0; release_time = 24.0)
        EpiBranch.apply_trace!(
            Quarantine(duration = Dirac(7.0)), earlier_start, nothing, 5.0, rng
        )
        @test isolation_time(earlier_start) == 5.0
        @test isolation_release_time(earlier_start) == 24.0

        # Overlapping the other way: the standing start, the trace's release.
        overlapping = Individual(id = 2)
        set_isolated!(overlapping, 5.0; release_time = 9.0)
        EpiBranch.apply_trace!(
            Quarantine(duration = Dirac(4.0)), overlapping, nothing, 8.0, rng
        )
        @test isolation_time(overlapping) == 5.0
        @test isolation_release_time(overlapping) == 12.0

        # A standing isolation that never lapses is not given an end.
        permanent = Individual(id = 3)
        set_isolated!(permanent, 10.0; release_time = Inf)
        EpiBranch.apply_trace!(
            Quarantine(duration = Dirac(2.0)), permanent, nothing, 5.0, rng
        )
        @test isolation_release_time(permanent) == Inf
    end

    @testset "Disjoint removals keep the later one rather than spanning" begin
        # One interval cannot hold two that do not meet, and spanning them
        # would block the gap between, when the case was under no removal at
        # all. The spent one goes, whichever side it is on.
        rng = StableRNG(1)

        # The standing removal ended before the trace arrives.
        lapsed = Individual(id = 1)
        set_isolated!(lapsed, 5.0; release_time = 7.0)
        EpiBranch.apply_trace!(
            Quarantine(duration = Dirac(14.0)), lapsed, nothing, 20.0, rng
        )
        @test isolation_time(lapsed) == 20.0
        @test isolation_release_time(lapsed) == 34.0
        # The trace is the removal in force, so it is recorded as one.
        @test is_isolated(lapsed)

        # The trace's own removal ends before a standing one begins, so the
        # standing removal is the one kept.
        future = Individual(id = 2)
        set_isolated!(future, 20.0; release_time = 22.0)
        EpiBranch.apply_trace!(
            Quarantine(duration = Dirac(0.5)), future, nothing, 10.0, rng
        )
        @test isolation_time(future) == 20.0
        @test isolation_release_time(future) == 22.0
    end

    @testset "Removals that touch exactly keep both" begin
        # `[5, 10)` and `[10, 14)` are one interval under the half-open
        # convention, so nothing is lost by holding them as `[5, 14)`.
        rng = StableRNG(1)
        touching = Individual(id = 1)
        set_isolated!(touching, 5.0; release_time = 10.0)
        EpiBranch.apply_trace!(
            Quarantine(duration = Dirac(4.0)), touching, nothing, 10.0, rng
        )
        @test isolation_time(touching) == 5.0
        @test isolation_release_time(touching) == 14.0
    end

    @testset "An unrecorded isolation keeps that status only while it is in force" begin
        # Where the trace replaces a spent isolation, the removal is the
        # trace's, so it must not inherit the old isolation's unrecorded mark —
        # otherwise the quarantine is invisible to the line list and to
        # isolation-triggered tracing.
        rng = StableRNG(1)
        replaced = Individual(id = 1)
        set_isolated!(replaced, 5.0; release_time = 7.0, unrecorded = true)
        EpiBranch.apply_trace!(
            Quarantine(duration = Dirac(14.0)), replaced, nothing, 20.0, rng
        )
        @test is_isolated(replaced)
        @test !EpiBranch._isolation_unrecorded(replaced)
    end

    @testset "An isolation layers over a standing quarantine" begin
        # The mirror of the trace path: an isolation starting earlier than a
        # standing quarantine must not discard the quarantine's release.
        iso = Isolation(delay = Dirac(1.0), duration = Dirac(2.0))
        state = empty_state(; rng = StableRNG(1))
        ind = Individual(id = 1)
        ind.state[:onset_time] = 8.0
        ind.state[:test_positive] = true
        set_isolated!(ind, 10.0; release_time = 24.0)
        EpiBranch.resolve_individual!(iso, ind, state)
        @test isolation_time(ind) == 9.0
        @test isolation_release_time(ind) == 24.0
    end

    @testset "A standing start that wins keeps its own detection status" begin
        # The standing removal is not recorded as a detection because it starts
        # after the case's own outcome. An isolation layering under it must not
        # turn it into one by asking its eligibility about a start the combine
        # discarded.
        mkstate() = empty_state(; rng = StableRNG(1))
        ind = Individual(id = 1, infection_time = 0.0)
        ind.state[:onset_time] = 4.0
        ind.state[:test_positive] = true
        ind.state[:outcome_time] = 8.0

        late = Isolation(delay = Dirac(16.0), duration = Dirac(14.0))
        EpiBranch.resolve_individual!(late, ind, mkstate())
        @test isolation_time(ind) == 20.0
        @test !is_isolated(ind)                      # after the outcome: no detection

        early = Isolation(delay = Dirac(1.0), duration = Dirac(2.0))
        EpiBranch.resolve_individual!(early, ind, mkstate())
        # The earlier interval [5, 7) does not meet [20, 34), so the standing
        # removal is kept, and with it its unrecorded status.
        @test isolation_time(ind) == 20.0
        @test isolation_release_time(ind) == 34.0
        @test !is_isolated(ind)
    end

    @testset "A zero-length removal removes nobody" begin
        # A day-resolution duration can legitimately draw 0, so it is accepted
        # and means no removal: a per-contact block needs
        # `event_t <= t < release_t` and blocks nothing, and the race finds
        # nothing to close a window with.
        iso = Isolation(delay = Dirac(1.0), duration = Dirac(0.0))
        ind = Individual(id = 1, infection_time = 0.0)
        ind.state[:onset_time] = 3.0
        ind.state[:test_positive] = true
        EpiBranch.resolve_individual!(
            iso, ind,
            empty_state(; rng = StableRNG(1))
        )
        @test isolation_time(ind) == 4.0
        @test isolation_release_time(ind) == 4.0
        @test EpiBranch.infectious_removal_time(iso, ind) == Inf
    end

    @testset "A removal duration must not be negative" begin
        # A release before its own start would read as no removal to a
        # per-contact block and as a permanent one to the race's window, so it
        # is refused at the draw rather than left to disagree.
        rng = StableRNG(1)
        for bad in (-1.0, NaN)
            contact = Individual(id = 1)
            @test_throws ArgumentError EpiBranch.apply_trace!(
                Quarantine(duration = bad), contact, nothing, 2.0, rng
            )
            isolated = Individual(id = 2)
            isolated.state[:onset_time] = 1.0
            isolated.state[:test_positive] = true
            @test_throws ArgumentError EpiBranch.resolve_individual!(
                Isolation(delay = Dirac(1.0), duration = bad),
                isolated,
                empty_state(; rng = StableRNG(1))
            )
        end
    end

    @testset "Revising a release to before its own start drops the entry" begin
        # A negative test ending a quarantine early (`revise_removal!`'s own
        # documented use case) must not invert the interval: a release at or
        # before the start describes no removal at all, the same as
        # `record_removal!` refusing one up front.
        ind = Individual(id = 1)
        handle = EpiBranch.record_removal!(ind, 5.0, 10.0)
        EpiBranch.revise_removal!(ind, handle; release = 2.0)
        @test EpiBranch.removal_stretches(ind) == EpiBranch._NO_STRETCHES

        isolated = Individual(id = 2)
        iso_handle = EpiBranch._set_isolated!(isolated, 5.0; release_time = 10.0)
        EpiBranch.revise_removal!(isolated, iso_handle; release = 2.0)
        @test !is_isolated(isolated)
        @test isolation_time(isolated) == Inf
        @test isolation_release_time(isolated) == Inf
    end

    @testset "Revising a zero-length isolation to qualify records a stretch" begin
        # A zero-length `_set_isolated!` call leaves no `removal_stretches`
        # entry, but must still leave something for a later `revise_removal!`
        # to find: lengthening it past its own start should block transmission
        # over the new window, not just move the isolation span.
        ind = Individual(id = 1)
        handle = EpiBranch._set_isolated!(ind, 5.0; release_time = 5.0)
        EpiBranch.revise_removal!(ind, handle; release = 10.0)
        @test isolation_release_time(ind) == 10.0
        @test EpiBranch.removal_stretches(ind) == [(5.0, 10.0)]
    end

    @testset "record_removal! widens the entry store for a later dual release" begin
        # A plain first call followed by one with an AD dual release must not
        # throw trying to fit the dual into a vector already committed to
        # `Float64` entries.
        ind = Individual(id = 1)
        EpiBranch.record_removal!(ind, 1.0, 2.0)
        dual_release = ForwardDiff.Dual(20.0, 1.0)
        handle = EpiBranch.record_removal!(ind, 5.0, dual_release)
        @test EpiBranch.removal_stretches(ind) == [(1.0, 2.0), (5.0, dual_release)]
        EpiBranch.revise_removal!(ind, handle; release = ForwardDiff.Dual(25.0, 1.0))
        @test last(EpiBranch.removal_stretches(ind))[2] == ForwardDiff.Dual(25.0, 1.0)
    end

    @testset "revise_removal! widens an entry to a dual release" begin
        # The entry itself started out `Float64`; revising it to a dual
        # release must widen it rather than narrowing the dual back down.
        ind = Individual(id = 1)
        handle = EpiBranch.record_removal!(ind, 5.0, 10.0)
        EpiBranch.revise_removal!(ind, handle; release = ForwardDiff.Dual(20.0, 1.0))
        @test only(EpiBranch.removal_stretches(ind)) == (5.0, ForwardDiff.Dual(20.0, 1.0))

        # Read `:_removal_entries` directly, since `isolation_release_time`
        # narrows every entry back to the individual's own element type no
        # matter how wide the stored entry is.
        isolated = Individual(id = 2)
        iso_handle = EpiBranch._set_isolated!(isolated, 5.0; release_time = 10.0)
        EpiBranch.revise_removal!(isolated, iso_handle; release = ForwardDiff.Dual(20.0, 1.0))
        span_entry = only(isolated.state[:_removal_entries])
        @test span_entry[4] == ForwardDiff.Dual(20.0, 1.0)
    end

    @testset "A released quarantine does not block a later, unrelated infection" begin
        # A contact traced and quarantined long before it is
        # actually infected, through another route, must not still be carrying
        # that old quarantine. The competing risk from tracing must respect the
        # release time, not just the isolation time.
        iso = Isolation(delay = Exponential(2.0), duration = Inf)
        ct = ContactTracing(
            probability = 1.0, delay = Dirac(0.0),
            action = Quarantine(duration = 2.0)
        )
        contact = Individual(id = 1, infection_time = 60.0)
        EpiBranch.apply_trace!(ct.action, contact, nothing, 10.0, StableRNG(1))

        @test EpiBranch.competing_risk(iso, contact, Individual(id = 2), nothing) === nothing
        risk = only(EpiBranch.competing_risk(ct, contact, Individual(id = 2), nothing))
        @test risk.event_time == 10.0
        @test risk.release_time == 12.0
        @test risk.block_probability == 1.0

        rng = StableRNG(1)
        state = empty_state(; rng = rng)
        # Within the quarantine window the block still stands…
        @test EpiBranch._risk_blocks(ct, contact, Individual(id = 2), state, 11.0)
        # …but it has lapsed well before the infection this contact actually
        # goes on to transmit from.
        @test !EpiBranch._risk_blocks(ct, contact, Individual(id = 2), state, 60.0)

        # `set_isolated!` returns the release it recorded, `Inf` saying the
        # removal never ends.
        release = set_isolated!(Individual(id = 3), 10.0; release_time = Inf)
        @test isinf(release)
    end

    @testset "duration has no default" begin
        @test_throws UndefKeywordError Isolation(
            delay = Exponential(2.0)
        )
    end

    @testset "duration gives a self-reported isolation a release time" begin
        iso = Isolation(delay = Dirac(2.0), duration = Dirac(5.0))
        state = empty_state(; rng = StableRNG(1))
        ind = Individual(id = 1)
        ind.state[:onset_time] = 1.0
        ind.state[:test_positive] = true
        EpiBranch.resolve_individual!(iso, ind, state)
        @test isolation_time(ind) ≈ 3.0 atol = 1.0e-6
        @test isolation_release_time(ind) ≈ 8.0 atol = 1.0e-6

        # Closing a continuous-time window permanently is only safe while the
        # isolation stands at the infection itself; a release before the
        # infection means no removal happened in the first place.
        early = Individual(id = 2, infection_time = 100.0)
        early.state[:onset_time] = 1.0
        early.state[:test_positive] = true
        EpiBranch.resolve_individual!(iso, early, state)
        @test EpiBranch.infectious_removal_time(iso, early) == Inf
    end

    @testset "Quarantine duration releases a standalone quarantine" begin
        q = Quarantine(duration = Dirac(2.0))
        rng = StableRNG(1)

        contact = Individual(id = 1, infection_time = 100.0)
        EpiBranch.apply_trace!(q, contact, nothing, 10.0, rng)
        @test isolation_time(contact) == 10.0
        @test isolation_release_time(contact) == 12.0
        # The quarantine is long over by the time this contact is infected
        # through another route, so it contributes no removal.
        ct = ContactTracing(TraceEveryone(), 1.0, Exponential(0.5), q)
        @test EpiBranch.infectious_removal_time(ct, contact) == Inf

        # A standing, earlier self-report keeps its own release untouched by a
        # later, losing trace.
        self_reported = Individual(id = 2)
        set_isolated!(self_reported, 3.0; release_time = 9.0)
        EpiBranch.apply_trace!(q, self_reported, nothing, 5.0, rng)
        @test isolation_time(self_reported) == 3.0
        @test isolation_release_time(self_reported) == 9.0
    end

    @testset "Quarantine duration has no default" begin
        @test_throws UndefKeywordError Quarantine()
    end

    @testset "Quarantine duration can read the contact's trace time" begin
        # A duration counted from exposure, such as "until 14 days after
        # exposure", needs the trace time to turn an end day into a length;
        # `ind.state[:trace_time]` must already be set when `duration` runs.
        attrs = (rng, ind) -> begin
            ind.state[:asymptomatic] = false
            ind.state[:onset_time] = ind.infection_time + 5.0
        end
        offspring = (rng, ind) -> ind.generation == 0 ? 1 : 0
        seen = Float64[]
        duration = (rng, ind) -> begin
            push!(seen, get(ind.state, :trace_time, NaN))
            return 14.0
        end
        model = ModelSpec(
            BranchingProcess(offspring, Dirac(1.0)); attributes = attrs,
            interventions = [
                Isolation(delay = Dirac(0.0), duration = 10.0),
                ContactTracing(
                    probability = 1.0, delay = Dirac(1.0),
                    action = Quarantine(; duration)
                ),
            ]
        )
        contact = simulate(model; rng = StableRNG(1)).individuals[2]
        @test seen == [contact.state[:trace_time]]
    end

    @testset "set_isolated! requires a release time" begin
        # The accessor is where an intervention written outside the package
        # removes a host, so it is the last place a removal could inherit
        # "forever" without saying so.
        @test_throws UndefKeywordError set_isolated!(Individual(id = 1), 4.0)
        @test isinf(set_isolated!(Individual(id = 2), 4.0; release_time = Inf))
        @test set_isolated!(Individual(id = 3), 4.0; release_time = 11.0) == 11.0
    end

    @testset "ContactTracing requires action" begin
        @test_throws ArgumentError ContactTracing(
            probability = 1.0, delay = Exponential(0.5)
        )
    end

    @testset "A Scheduled reset restores a standing isolation's record" begin
        iso = Isolation(delay = Dirac(2.0), duration = Inf)
        state = empty_state(; rng = StableRNG(1))
        # A self-report at 3.0, after the outcome at 2.0, revises a standing
        # isolation at 6.0 and is then undone.
        function revised_and_reset(standing_unrecorded)
            ind = Individual(id = 1)
            ind.state[:onset_time] = 1.0
            ind.state[:test_positive] = true
            ind.state[:outcome_time] = 2.0
            set_isolated!(ind, 6.0; release_time = 9.0, unrecorded = standing_unrecorded)
            EpiBranch.resolve_individual!(iso, ind, state)
            @test isolation_time(ind) ≈ 3.0 atol = 1.0e-6
            EpiBranch.reset!(iso, ind)
            return ind
        end

        unrecorded = revised_and_reset(true)
        @test isolation_time(unrecorded) == 6.0
        @test isolation_release_time(unrecorded) == 9.0
        @test EpiBranch._isolation_in_force(unrecorded)
        @test !is_isolated(unrecorded)

        recorded = revised_and_reset(false)
        @test isolation_time(recorded) == 6.0
        @test isolation_release_time(recorded) == 9.0
        @test is_isolated(recorded)
    end

    @testset "Asymptomatic cases are not isolated" begin
        rng = StableRNG(42)
        iso = Isolation(delay = Exponential(1.0), duration = Inf)
        clinical_asymp = clinical_presentation(
            incubation_period = LogNormal(1.5, 0.5),
            prob_asymptomatic = 0.5
        )

        state = simulate(
            ModelSpec(
                BranchingProcess(Poisson(3.0), Exponential(5.0));
                interventions = [iso], attributes = clinical_asymp
            );
            max_cases = 500, rng = rng
        )

        for ind in individuals(state)
            if is_asymptomatic(ind)
                @test !is_isolated(ind)
            end
        end
        @test any(is_asymptomatic, individuals(state))
    end

    @testset "Test sensitivity affects isolation" begin
        iso = Isolation(delay = Exponential(1.0), test_sensitivity = 0.0, duration = Inf)

        state = simulate(
            ModelSpec(
                BranchingProcess(Poisson(2.0), Exponential(5.0));
                interventions = [iso], attributes = clinical
            );
            max_cases = 100, rng = StableRNG(42)
        )

        n_isolated = count(is_isolated, individuals(state))
        @test n_isolated == 0
    end

    @testset "Hazard-based isolation reduces more with early isolation" begin
        rng1 = StableRNG(42)
        iso_fast = Isolation(delay = Exponential(0.5), duration = Inf)
        results_fast = simulate(
            ModelSpec(
                BranchingProcess(Poisson(3.0), Exponential(5.0));
                interventions = [iso_fast], attributes = clinical
            ),
            200; max_cases = 200, rng = rng1
        )

        rng2 = StableRNG(42)
        iso_slow = Isolation(delay = Exponential(10.0), duration = Inf)
        results_slow = simulate(
            ModelSpec(
                BranchingProcess(Poisson(3.0), Exponential(5.0));
                interventions = [iso_slow], attributes = clinical
            ),
            200; max_cases = 200, rng = rng2
        )

        @test containment_probability(results_fast).proportion >= containment_probability(results_slow).proportion
    end

    @testset "Intervention initialises state on individuals" begin
        rng = StableRNG(42)
        iso = Isolation(delay = Exponential(1.0), duration = Inf)
        ct = ContactTracing(
            probability = 0.5, delay = Exponential(1.0),
            action = Quarantine(duration = Inf)
        )

        state = simulate(
            ModelSpec(
                BranchingProcess(Poisson(2.0), Exponential(5.0));
                interventions = [iso, ct], attributes = clinical
            );
            max_cases = 20, rng = rng
        )

        for ind in individuals(state)
            @test haskey(ind.state, :isolated)
            @test haskey(ind.state, :traced)
        end
    end

    @testset "Missing init gives helpful error" begin
        iso = Isolation(delay = Exponential(1.0), duration = Inf)

        @test_throws ErrorException simulate(
            ModelSpec(BranchingProcess(Poisson(2.0), Exponential(5.0)); interventions = [iso]);
            max_cases = 10, rng = StableRNG(42)
        )
    end

    @testset "attribute list works" begin
        rng = StableRNG(42)
        init_fn = [
            CLINICAL,
            demographics(age_distribution = Normal(40, 15)),
        ]

        state = simulate(
            ModelSpec(BranchingProcess(Poisson(2.0), Exponential(5.0)); attributes = init_fn);
            max_cases = 50, rng = rng
        )

        ind = individuals(state)[1]
        @test haskey(ind.state, :onset_time)
        @test haskey(ind.state, :age)
        @test haskey(ind.state, :sex)
    end

    @testset "Ring vaccination" begin
        @testset "Leaky mode reduces transmission" begin
            iso = Isolation(delay = Exponential(1.0), duration = Inf)
            ct = ContactTracing(
                probability = 1.0, delay = Exponential(0.5),
                action = Quarantine(duration = Inf)
            )

            rng1 = StableRNG(42)
            rv = RingVaccination(leaky_efficacy = 0.9)
            results_vacc = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(3.0), Exponential(5.0));
                    interventions = [iso, ct, rv], attributes = clinical
                ),
                100; max_cases = 200, rng = rng1
            )

            rng2 = StableRNG(42)
            results_no_vacc = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(3.0), Exponential(5.0));
                    interventions = [iso, ct], attributes = clinical
                ),
                100; max_cases = 200, rng = rng2
            )

            @test containment_probability(results_vacc).proportion >=
                containment_probability(results_no_vacc).proportion
        end

        @testset "All-or-nothing mode" begin
            iso = Isolation(delay = Exponential(1.0), duration = Inf)
            ct = ContactTracing(
                probability = 1.0, delay = Exponential(0.5),
                action = Quarantine(duration = Inf)
            )
            rv = RingVaccination(all_or_nothing_efficacy = 0.8, leaky_efficacy = 1.0)

            state = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(3.0), Exponential(5.0));
                    interventions = [iso, ct, rv], attributes = clinical
                );
                max_cases = 100, rng = StableRNG(42)
            )

            n_vaccinated = count(is_vaccinated, individuals(state))
            @test n_vaccinated > 0

            for ind in individuals(state)
                @test haskey(ind.state, :vaccinated)
                @test haskey(ind.state, :vaccination_time)
            end
        end

        @testset "Delay to immunity" begin
            iso = Isolation(delay = Exponential(1.0), duration = Inf)
            ct = ContactTracing(
                probability = 1.0, delay = Exponential(0.5),
                action = Quarantine(duration = Inf)
            )

            rng1 = StableRNG(42)
            rv_instant = RingVaccination(leaky_efficacy = 0.9, delay_to_immunity = 0.0)
            results_instant = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(3.0), Exponential(5.0));
                    interventions = [iso, ct, rv_instant], attributes = clinical
                ),
                200; max_cases = 200, rng = rng1
            )

            rng2 = StableRNG(42)
            rv_delayed = RingVaccination(leaky_efficacy = 0.9, delay_to_immunity = 14.0)
            results_delayed = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(3.0), Exponential(5.0));
                    interventions = [iso, ct, rv_delayed], attributes = clinical
                ),
                200; max_cases = 200, rng = rng2
            )

            # Instant immunity should contain at least as well as delayed
            @test containment_probability(results_instant).proportion >=
                containment_probability(results_delayed).proportion - 0.05
        end

        @testset "Waning immunity" begin
            # A dose that can no longer abort anything must not draw, or it shifts every
            # later draw in the run.
            @testset "A fully waned post-exposure dose leaves the stream untouched" begin
                clinical = clinical_presentation(
                    incubation_period = LogNormal(1.5, 0.5), prob_asymptomatic = 0.0
                )
                iso = Isolation(
                    delay = Exponential(1.0),
                    post_isolation_transmission = 0.4, duration = Inf
                )
                ct = ContactTracing(
                    probability = 0.8,
                    delay = Exponential(0.5),
                    action = FlagOnly()
                )
                process = BranchingProcess(Poisson(2.2), Exponential(5.0))
                cases(interventions) = sum(1:40) do seed
                    state = simulate(
                        ModelSpec(
                            process; interventions = interventions,
                            attributes = clinical
                        );
                        max_cases = 400, rng = StableRNG(seed)
                    )
                    count(is_infected, individuals(state))
                end

                none = cases([iso, ct])
                waned = cases(
                    [
                        iso, ct,
                        RingVaccination(
                            leaky_efficacy = 0.0, post_exposure_efficacy = 0.8,
                            leaky_waning = dt -> 0.0
                        ),
                    ]
                )
                @test waned == none
            end

            # Probe the closure `_susceptibility_risk` builds directly, at
            # increasing times since immunity onset (`delay_to_immunity = 0`,
            # so immunity onset coincides with vaccination).
            decay(dt) = exp(-dt / 10.0)
            rv = RingVaccination(leaky_efficacy = 0.9, leaky_waning = decay)
            contact = Individual(id = 2)
            EpiBranch._record_vaccination!(rv, contact, 0.0, StableRNG(1))

            dts = [0.0, 5.0, 20.0, 100.0]
            probs = map(dts) do dt
                contact.infection_time = dt
                risk = EpiBranch._susceptibility_risk(rv, contact)
                EpiBranch.sample_value(
                    risk.block_probability, StableRNG(1), nothing, contact, nothing
                )
            end

            @test probs ≈ 0.9 .* decay.(dts)
            @test issorted(probs, rev = true)
            @test allunique(probs)

            @testset "Fully decayed waning blocks nothing" begin
                rv0 = RingVaccination(leaky_efficacy = 0.9, leaky_waning = dt -> 0.0)
                contact0 = Individual(id = 3)
                EpiBranch._record_vaccination!(rv0, contact0, 0.0, StableRNG(1))
                contact0.infection_time = 50.0
                risk = EpiBranch._susceptibility_risk(rv0, contact0)
                @test EpiBranch.sample_value(
                    risk.block_probability, StableRNG(1), nothing, contact0, nothing
                ) == 0.0
            end

            @testset "Waning at full strength matches the constant-protection risk" begin
                rv1 = RingVaccination(leaky_efficacy = 0.9, leaky_waning = dt -> 1.0)
                contact1 = Individual(id = 4)
                EpiBranch._record_vaccination!(rv1, contact1, 0.0, StableRNG(1))
                contact1.infection_time = 30.0
                risk = EpiBranch._susceptibility_risk(rv1, contact1)
                @test EpiBranch.sample_value(
                    risk.block_probability, StableRNG(1), nothing, contact1, nothing
                ) == 0.9
            end

            @testset "Onward-infectiousness risk also wanes" begin
                rv2 = RingVaccination(
                    leaky_efficacy = 0.0, infectiousness_efficacy = 0.8, leaky_waning = decay
                )
                parent = Individual(id = 5)
                EpiBranch._record_vaccination!(rv2, parent, 0.0, StableRNG(1))
                contact2 = Individual(id = 6)

                risk = EpiBranch._onward_risk(rv2, parent, contact2)

                contact2.infection_time = 0.0
                prob_now = EpiBranch.sample_value(
                    risk.block_probability, StableRNG(1), parent, contact2, nothing
                )
                contact2.infection_time = 40.0
                prob_later = EpiBranch.sample_value(
                    risk.block_probability, StableRNG(1), parent, contact2, nothing
                )

                @test prob_now ≈ 0.8
                @test prob_later ≈ 0.8 * decay(40.0)
                @test prob_later < prob_now
            end

            # The post-exposure block for a dose already in place at exposure
            # wanes with the same factor as `leaky_efficacy`.
            function contact_block(rv; exposure)
                c = Individual(id = 7)
                EpiBranch._record_vaccination!(rv, c, 0.0, StableRNG(1))
                c.infection_time = exposure
                risk = EpiBranch._contact_risk(rv, c)
                return EpiBranch.sample_value(
                    risk.block_probability, StableRNG(1), nothing, c, nothing
                )
            end

            @testset "A fully waned post-exposure dose blocks nothing" begin
                rv3 = RingVaccination(
                    leaky_efficacy = 0.0, post_exposure_efficacy = 0.8,
                    leaky_waning = dt -> 0.0
                )
                @test contact_block(rv3; exposure = 100.0) == 0.0
            end

            @testset "A partially waned post-exposure dose blocks less" begin
                rv4 = RingVaccination(
                    leaky_efficacy = 0.0, post_exposure_efficacy = 0.8,
                    leaky_waning = decay
                )
                @test contact_block(rv4; exposure = 0.0) ≈ 0.8
                @test contact_block(rv4; exposure = 20.0) ≈ 0.8 * decay(20.0)
            end

            @testset "Waning takes the combined block below post-exposure protection" begin
                rv5 = RingVaccination(
                    leaky_efficacy = 0.5, post_exposure_efficacy = 0.8,
                    leaky_waning = decay
                )
                @test contact_block(rv5; exposure = 0.0) ≈ 1 - 0.5 * 0.2
                retained = decay(20.0)
                waned = contact_block(rv5; exposure = 20.0)
                @test waned ≈ 1 - (1 - 0.5 * retained) * (1 - 0.8 * retained)
                @test waned < 0.8
            end

            @testset "The abort takes the protection retained at immunity onset" begin
                c = Individual(id = 8, infection_time = 10.0)
                c.state[:incubation_period] = 6.0
                c.state[:onset_time] = 16.0
                rv6 = RingVaccination(
                    leaky_efficacy = 0.0, post_exposure_efficacy = 1.0,
                    leaky_waning = dt -> dt == 0.0 ? 0.0 : 1.0
                )
                EpiBranch._abort_infection!(rv6, c, 12.0, StableRNG(1))
                @test !haskey(c.state, :infection_aborted_time)

                rv7 = RingVaccination(
                    leaky_efficacy = 0.0, post_exposure_efficacy = 1.0,
                    leaky_waning = dt -> 1.0
                )
                EpiBranch._abort_infection!(rv7, c, 12.0, StableRNG(1))
                @test c.state[:infection_aborted_time] == 12.0

                @testset "Waning scales the value each individual was given" begin
                    # `leaky_efficacy`, `infectiousness_efficacy` and `post_exposure_efficacy`
                    # drawn per individual, and an immunity time drawn with them:
                    # waning scales each contact's own draw, on the clock that
                    # starts at that contact's own immunity onset.
                    rv8 = RingVaccination(
                        leaky_efficacy = Uniform(0.3, 0.9),
                        post_exposure_efficacy = (rng, ind) -> 0.6,
                        infectiousness_efficacy = Uniform(0.2, 0.8),
                        delay_to_immunity = Uniform(7.0, 21.0), leaky_waning = decay
                    )
                    c = Individual(id = 9)
                    EpiBranch._record_vaccination!(rv8, c, 3.0, StableRNG(7))
                    eff = vaccine_efficacy(c)
                    onward = c.state[:vaccine_draw].infectious
                    imm_t = immunity_time(c)
                    @test 0.3 <= eff <= 0.9
                    @test 0.2 <= onward <= 0.8
                    @test 10.0 <= imm_t <= 24.0  # vaccinated at 3, plus the drawn delay

                    c.infection_time = imm_t + 20.0
                    retained = decay(20.0)
                    @test EpiBranch.sample_value(
                        EpiBranch._contact_risk(rv8, c).block_probability,
                        StableRNG(1), nothing, c, nothing
                    ) ≈
                        1 - (1 - eff * retained) * (1 - 0.6 * retained)

                    other = Individual(id = 10, infection_time = imm_t + 20.0)
                    @test EpiBranch.sample_value(
                        EpiBranch._onward_risk(rv8, c, other).block_probability,
                        StableRNG(1), c, other, nothing
                    ) ≈ onward * retained

                    # The abort takes the contact's own post-exposure draw at
                    # `waning(0)`, which `decay` leaves at full strength.
                    @test EpiBranch._post_exposure_efficacy(rv8, c) *
                        EpiBranch._retained(decay, 0.0) ≈ 0.6
                end
            end
        end

        @testset "Distributional delay_to_immunity samples once per contact" begin
            # A vaccine that takes one to three weeks to protect. The draw
            # is stored on the contact at vaccination time (see
            # `_record_vaccination!`), so every exposure it faces reads
            # back the same immunity time.
            iso = Isolation(delay = Exponential(1.0), duration = Inf)
            ct = ContactTracing(
                probability = 1.0, delay = Exponential(0.5),
                action = Quarantine(duration = Inf)
            )
            rv = RingVaccination(leaky_efficacy = 0.9, delay_to_immunity = Uniform(7.0, 21.0))
            state = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(3.0), Exponential(5.0));
                    interventions = [iso, ct, rv], attributes = clinical
                );
                condition = 50:300, max_cases = 300, rng = StableRNG(12)
            )
            delays = [
                immunity_time(ind) - ind.state[:vaccination_time]
                    for ind in individuals(state) if is_vaccinated(ind)
            ]
            @test !isempty(delays)
            @test all(7.0 .<= delays .<= 21.0)
            # Variation confirms a fresh draw per contact, not one sample
            # reused across all of them.
            @test length(unique(delays)) > 5

            # Exposures from several infectors all meet the one stored draw.
            contact = Individual(id = 3, parent_id = 1, infection_time = 5.0)
            EpiBranch._record_vaccination!(rv, contact, 6.0, StableRNG(4))
            for parent_id in 1:3
                parent = Individual(id = parent_id, infection_time = 0.0)
                risk = EpiBranch.competing_risk(rv, parent, contact, nothing)
                @test risk.event_time == immunity_time(contact)
            end
        end

        @testset "delay_to_immunity accepts a function" begin
            iso = Isolation(delay = Exponential(1.0), duration = Inf)
            ct = ContactTracing(
                probability = 1.0, delay = Exponential(0.5),
                action = Quarantine(duration = Inf)
            )
            attrs = [clinical, demographics(age_distribution = Uniform(0, 90))]
            rv = RingVaccination(
                leaky_efficacy = 0.9,
                delay_to_immunity = (rng, ind) -> ind.state[:age] >= 50 ? 1.0 : 30.0
            )
            state = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(3.0), Exponential(5.0));
                    interventions = [iso, ct, rv], attributes = attrs
                );
                condition = 50:300, max_cases = 300, rng = StableRNG(2)
            )
            vaccinated = filter(is_vaccinated, individuals(state))
            @test !isempty(vaccinated)  # otherwise the test is vacuous
            for ind in vaccinated
                @test immunity_time(ind) ==
                    ind.state[:vaccination_time] + (ind.state[:age] >= 50 ? 1.0 : 30.0)
            end
        end

        @testset "Coverage thins vaccinations" begin
            iso = Isolation(delay = Exponential(1.0), duration = Inf)
            ct = ContactTracing(
                probability = 1.0, delay = Exponential(0.5),
                action = Quarantine(duration = Inf)
            )

            # Coverage = 0 means nobody gets vaccinated, even though traced.
            rv_zero = RingVaccination(leaky_efficacy = 0.9, coverage = 0.0)
            state = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(3.0), Exponential(5.0));
                    interventions = [iso, ct, rv_zero], attributes = clinical
                );
                max_cases = 100, rng = StableRNG(42)
            )
            @test count(is_vaccinated, individuals(state)) == 0
            @test count(is_traced, individuals(state)) > 0

            # Coverage = 1 reproduces the previous behaviour: every eligible
            # traced contact is vaccinated.
            rv_full = RingVaccination(leaky_efficacy = 0.9, coverage = 1.0)
            state_full = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(3.0), Exponential(5.0));
                    interventions = [iso, ct, rv_full], attributes = clinical
                );
                max_cases = 100, rng = StableRNG(42)
            )
            n_vacc_full = count(is_vaccinated, individuals(state_full))
            @test n_vacc_full > 0

            # Partial coverage gives strictly fewer vaccinations than full
            # coverage (over enough simulations).
            rv_partial = RingVaccination(leaky_efficacy = 0.9, coverage = 0.3)
            n_vacc_partial = sum(
                count(is_vaccinated, individuals(s))
                    for s in simulate(
                        ModelSpec(
                            BranchingProcess(Poisson(3.0), Exponential(5.0));
                            interventions = [iso, ct, rv_partial], attributes = clinical
                        ),
                        30; max_cases = 100, rng = StableRNG(7)
                    )
            )
            n_vacc_full_batch = sum(
                count(is_vaccinated, individuals(s))
                    for s in simulate(
                        ModelSpec(
                            BranchingProcess(Poisson(3.0), Exponential(5.0));
                            interventions = [iso, ct, rv_full], attributes = clinical
                        ),
                        30; max_cases = 100, rng = StableRNG(7)
                    )
            )
            @test n_vacc_partial < n_vacc_full_batch
        end

        @testset "Coverage accepts a function" begin
            # Age-conditional coverage: 50+ always vaccinated, under-50 never.
            attrs = [clinical, demographics(age_distribution = Uniform(0, 90))]
            iso = Isolation(delay = Exponential(0.5), duration = Inf)
            ct = ContactTracing(
                probability = 1.0, delay = Exponential(0.5),
                action = Quarantine(duration = Inf)
            )
            rv = RingVaccination(
                leaky_efficacy = 0.9,
                coverage = (rng, ind) -> ind.state[:age] >= 50 ? 1.0 : 0.0
            )
            state = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(3.0), Exponential(5.0));
                    interventions = [iso, ct, rv], attributes = attrs
                );
                max_cases = 200, rng = StableRNG(101)
            )
            for ind in individuals(state)
                is_vaccinated(ind) && @test ind.state[:age] >= 50
            end
        end

        @testset "Eligibility window skips late vaccinations" begin
            # With a long isolation delay, only some traced contacts are
            # within a tight window. A short window should produce strictly
            # fewer vaccinations than an infinite one.
            iso = Isolation(delay = Exponential(5.0), duration = Inf)
            ct = ContactTracing(
                probability = 1.0, delay = Exponential(1.0),
                action = Quarantine(duration = Inf)
            )

            rv_inf = RingVaccination(leaky_efficacy = 0.9, eligibility_window = Inf)
            n_inf = sum(
                count(is_vaccinated, individuals(s))
                    for s in simulate(
                        ModelSpec(
                            BranchingProcess(Poisson(3.0), Exponential(5.0));
                            interventions = [iso, ct, rv_inf], attributes = clinical
                        ),
                        50; max_cases = 100, rng = StableRNG(3)
                    )
            )

            rv_narrow = RingVaccination(leaky_efficacy = 0.9, eligibility_window = 1.0)
            states_narrow = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(3.0), Exponential(5.0));
                    interventions = [iso, ct, rv_narrow], attributes = clinical
                ),
                50; max_cases = 100, rng = StableRNG(3)
            )
            n_narrow = sum(count(is_vaccinated, individuals(s)) for s in states_narrow)
            @test n_narrow < n_inf

            # Every vaccinated contact must satisfy the window.
            for state in states_narrow
                for ind in filter(is_infected, individuals(state))
                    if is_vaccinated(ind)
                        @test isolation_time(ind) - ind.infection_time <= 1.0
                    end
                end
            end
        end

        @testset "An eligibility window admits a contact not yet exposed" begin
            # A never-exposed individual's infection time is NaN; no time has
            # passed since an exposure, so any window admits it.
            unexposed = Individual(id = 1, infection_time = NaN)
            @test EpiBranch._within_window(Inf, unexposed, 3.0)
            @test EpiBranch._within_window(21.0, unexposed, 3.0)
            exposed = Individual(id = 2, infection_time = 1.0)
            @test !EpiBranch._within_window(1.0, exposed, 3.0)
        end

        @testset "A dose given while pending is withdrawn once settling excludes it" begin
            # A network or household race admits a dose for a contact not yet
            # exposed as though the window were open (see the previous
            # testset), then learns the contact's real infection time once
            # the race settles it.
            rv = RingVaccination(leaky_efficacy = 0.9, eligibility_window = 2.0)
            state = empty_state(BranchingProcess(Poisson(0.0)); rng = StableRNG(1))
            ind = Individual(
                id = 1, infection_time = NaN,
                state = Dict{Symbol, Any}(:traced => true, :trace_time => 5.0)
            )
            EpiBranch.initialise_individual!(rv, ind, state)
            action = only(EpiBranch.intervention_actions(rv, state, [ind]))
            EpiBranch.admit_actions!(rv, state, [action])
            @test is_vaccinated(ind)
            @test ind.state[:vaccination_time] == 5.0

            # The dose, given at day 5, falls 5 days after the infection the
            # race now settles at day 0, outside the 2-day window.
            ind.infection_time = 0.0
            EpiBranch.on_infection_settled!(rv, ind, state, StableRNG(2))
            @test !is_vaccinated(ind)
            @test ind.state[:vaccination_time] == Inf
            @test vaccine_efficacy(ind) === nothing
        end

        @testset "A dose the settled exposure still covers stands" begin
            rv = RingVaccination(leaky_efficacy = 0.9, eligibility_window = 2.0)
            state = empty_state(BranchingProcess(Poisson(0.0)); rng = StableRNG(1))
            ind = Individual(
                id = 1, infection_time = NaN,
                state = Dict{Symbol, Any}(:traced => true, :trace_time => 5.0)
            )
            EpiBranch.initialise_individual!(rv, ind, state)
            action = only(EpiBranch.intervention_actions(rv, state, [ind]))
            EpiBranch.admit_actions!(rv, state, [action])

            ind.infection_time = 4.0
            EpiBranch.on_infection_settled!(rv, ind, state, StableRNG(2))
            @test is_vaccinated(ind)
            @test ind.state[:vaccination_time] == 5.0
        end

        @testset "Doses are timed at the trace, whatever the trace action" begin
            # A ring member is vaccinated when the tracing team reaches
            # them, so `:vaccination_time` is the trace time.
            iso = Isolation(delay = Exponential(2.0), duration = Inf)
            for quarantine in (true, false)
                ct = ContactTracing(
                    probability = 1.0,
                    delay = Exponential(1.0),
                    action = quarantine ? Quarantine(duration = Inf) : FlagOnly()
                )
                rv = RingVaccination(leaky_efficacy = 0.9)
                state = simulate(
                    ModelSpec(
                        BranchingProcess(Poisson(2.0), Exponential(5.0));
                        interventions = [iso, ct, rv], attributes = clinical
                    );
                    condition = 50:200, max_cases = 200, rng = StableRNG(11)
                )
                n_checked = 0
                for ind in individuals(state)
                    is_vaccinated(ind) || continue
                    n_checked += 1
                    @test ind.state[:vaccination_time] == ind.state[:trace_time]
                end
                @test n_checked > 0  # otherwise the test is vacuous
            end
        end

        @testset "Asymptomatic traced contacts are vaccinated" begin
            # Without a quarantine, tracing records an isolation time only
            # for contacts with a known onset, and an asymptomatic ring
            # member still gets a dose.
            clinical_asymp = clinical_presentation(
                incubation_period = LogNormal(1.5, 0.5),
                prob_asymptomatic = 0.3
            )
            iso = Isolation(delay = Exponential(2.0), duration = Inf)
            ct = ContactTracing(
                probability = 1.0,
                delay = Exponential(1.0),
                action = FlagOnly()
            )
            rv = RingVaccination(leaky_efficacy = 0.9)

            state = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(2.0), Exponential(5.0));
                    interventions = [iso, ct, rv], attributes = clinical_asymp
                );
                condition = 50:200, max_cases = 200, rng = StableRNG(1)
            )
            traced_asymp = filter(
                ind -> is_traced(ind) && get(ind.state, :asymptomatic, false),
                individuals(state)
            )
            @test !isempty(traced_asymp)  # otherwise the test is vacuous
            @test all(is_vaccinated, traced_asymp)
        end

        @testset "Second dose" begin
            iso = Isolation(delay = Exponential(2.0), duration = Inf)
            ct = ContactTracing(
                probability = 1.0,
                delay = Exponential(1.0), action = Quarantine(duration = Inf)
            )
            prime = RingVaccination(
                leaky_efficacy = 0.6, delay_to_immunity = 21.0,
                dose_label = :prime
            )
            process = BranchingProcess(Poisson(2.0), Exponential(5.0))

            @testset "Given dose_delay days after the prime" begin
                boost = RingVaccination(
                    leaky_efficacy = 0.5, dose_delay = 28.0,
                    delay_to_immunity = 14.0, requires_dose = :prime,
                    dose_label = :boost
                )
                state = simulate(
                    ModelSpec(
                        process; interventions = [iso, ct, prime, boost],
                        attributes = clinical
                    );
                    condition = 50:200, max_cases = 200, rng = StableRNG(5)
                )
                n_boosted = 0
                for ind in individuals(state)
                    get(ind.state, :vaccinated_boost, false) || continue
                    n_boosted += 1
                    @test ind.state[:vaccination_time_boost] ==
                        ind.state[:vaccination_time_prime] + 28.0
                end
                @test n_boosted > 0  # otherwise the test is vacuous
            end

            @testset "A distributional dose_delay is judged on its support" begin
                spec(ivs) = ModelSpec(process; interventions = ivs, attributes = clinical)
                prime_delayed = RingVaccination(
                    leaky_efficacy = 0.6,
                    delay_to_immunity = 21.0, dose_delay = 30.0, dose_label = :prime
                )
                boost(delay) = RingVaccination(
                    leaky_efficacy = 0.5, dose_delay = delay,
                    delay_to_immunity = 14.0, requires_dose = :prime, dose_label = :boost
                )

                # Every draw falls before the prime, so the boost could never be
                # given.
                @test_throws ArgumentError spec(
                    [iso, ct, prime_delayed, boost(Uniform(0.0, 7.0))]
                )
                # Supports that cannot cross are accepted in silence.
                @test (
                    @test_logs spec([iso, ct, prime_delayed, boost(Uniform(30.0, 42.0))])
                ) isa
                    ModelSpec
                # A function cannot be read statically and goes unchecked.
                @test (
                    @test_logs spec([iso, ct, prime_delayed, boost((rng, ind) -> 0.0)])
                ) isa
                    ModelSpec
                # An unbounded support names no number worth quoting.
                logs, unbounded = Test.collect_test_logs() do
                    spec([iso, ct, prime_delayed, boost(Normal(35.0, 3.0))])
                end
                @test unbounded isa ModelSpec
                message = string(only(logs).message)
                @test occursin("has no lower bound", message)
                @test !occursin("-Inf", message)

                # Overlapping supports warn, and at run time the contacts whose
                # boost draw falls before their prime go without it.
                overlapping = [iso, ct, prime_delayed, boost(Uniform(10.0, 50.0))]
                @test_logs (:warn, r"can fall before dose :prime") match_mode = :any spec(overlapping)
                state = simulate(
                    spec(overlapping);
                    condition = 50:300, max_cases = 300, rng = StableRNG(6)
                )
                primed = count(
                    ind -> get(ind.state, :vaccinated_prime, false), individuals(state)
                )
                boosted = [
                    ind
                        for ind in individuals(state)
                        if get(ind.state, :vaccinated_boost, false)
                ]
                @test primed > 0
                @test length(boosted) < primed
                for ind in boosted
                    @test ind.state[:vaccination_time_boost] >=
                        ind.state[:vaccination_time_prime]
                end
            end

            @testset "dose_delay accepts a function" begin
                boost = RingVaccination(
                    leaky_efficacy = 0.5,
                    dose_delay = (rng, ind) -> iseven(ind.id) ? 10.0 : 20.0,
                    requires_dose = :prime, dose_label = :boost
                )
                state = simulate(
                    ModelSpec(
                        process; interventions = [iso, ct, prime, boost],
                        attributes = clinical
                    );
                    condition = 50:200, max_cases = 200, rng = StableRNG(6)
                )
                boosted = filter(
                    ind -> get(ind.state, :vaccinated_boost, false),
                    individuals(state)
                )
                @test !isempty(boosted)  # otherwise the test is vacuous
                for ind in boosted
                    # Compared against the trace the dose is timed from, since
                    # subtracting the two dose times loses the last bit.
                    @test ind.state[:vaccination_time_boost] ==
                        ind.state[:trace_time] + (iseven(ind.id) ? 10.0 : 20.0)
                end
            end

            @testset "An unreachable contact draws no dose_delay" begin
                rv = RingVaccination(leaky_efficacy = 0.5, dose_delay = Uniform(1.0, 2.0))
                state = EpiBranch.new_state(
                    process,
                    EpiBranch.AbstractClinicalTransition[], NoAttributes(), StableRNG(7)
                )
                contact = Individual(id = 2, parent_id = 1, infection_time = 0.0)
                contact.state[:traced] = true
                contact.state[:trace_time] = Inf
                EpiBranch.apply_actions!(rv, state, [contact])
                @test !is_vaccinated(contact)
                @test rand(state.rng) == rand(StableRNG(7))
            end

            @testset "A delay reporting no support goes unchecked" begin
                spec(ivs) = ModelSpec(process; interventions = ivs, attributes = clinical)
                lone = RingVaccination(leaky_efficacy = 0.5, dose_delay = _UnboundedDelay())
                @test (@test_logs spec([iso, ct, lone])) isa ModelSpec
                boost = RingVaccination(
                    leaky_efficacy = 0.5, dose_delay = _UnboundedDelay(),
                    requires_dose = :prime, dose_label = :boost
                )
                @test (@test_logs spec([iso, ct, prime, boost])) isa ModelSpec
                # An unreadable support leaves an protection possibly positive, so
                # the fields it needs are still required.
                unreadable = RingVaccination(
                    leaky_efficacy = 0.0,
                    post_exposure_efficacy = _UnboundedDelay()
                )
                @test :incubation_period in EpiBranch.required_fields(unreadable)
                # A distribution that can only be zero aborts nothing.
                never = RingVaccination(leaky_efficacy = 0.0, post_exposure_efficacy = Dirac(0.0))
                @test :incubation_period ∉ EpiBranch.required_fields(never)
            end

            @testset "requires_dose gates the boost on the prime" begin
                # Nobody is primed, so nobody can be boosted.
                prime_none = RingVaccination(
                    leaky_efficacy = 0.6, coverage = 0.0,
                    dose_label = :prime
                )
                boost = RingVaccination(
                    leaky_efficacy = 0.5, requires_dose = :prime,
                    dose_label = :boost
                )
                state = simulate(
                    ModelSpec(
                        process;
                        interventions = [iso, ct, prime_none, boost],
                        attributes = clinical
                    );
                    condition = 50:200, max_cases = 200, rng = StableRNG(5)
                )
                @test count(is_traced, individuals(state)) > 0
                @test !any(
                    i -> get(i.state, :vaccinated_boost, false),
                    individuals(state)
                )
            end

            @testset "a dispatched prerequisite is met by either prime" begin
                rule = _EitherDose(:prime_a, :prime_b)
                boost = RingVaccination(
                    leaky_efficacy = 0.5, requires_dose = rule, dose_label = :boost
                )
                @test EpiBranch.required_dose(boost) === rule
                make_prime(label, coverage) = RingVaccination(
                    leaky_efficacy = 0.6, coverage = coverage, dose_label = label
                )
                run(a, b) = simulate(
                    ModelSpec(
                        process;
                        interventions = [iso, ct, make_prime(:prime_a, a), make_prime(:prime_b, b), boost],
                        attributes = clinical
                    );
                    condition = 50:200, max_cases = 200, rng = StableRNG(5)
                )
                boosted(state) = count(
                    i -> get(i.state, :vaccinated_boost, false), individuals(state)
                )
                @test boosted(run(0.0, 1.0)) > 0
                @test boosted(run(1.0, 0.0)) > 0
                @test boosted(run(0.0, 0.0)) == 0
                # Every label the rule reads must be given earlier in the stack.
                @test_throws ArgumentError ModelSpec(
                    process; interventions = [iso, ct, make_prime(:prime_a, 1.0), boost],
                    attributes = clinical
                )
            end

            @testset "a rule without required_dose_labels is refused" begin
                struct _UnlabelledRule end
                EpiBranch.has_required_dose(::_UnlabelledRule, ind, t) = true
                @test_throws ArgumentError EpiBranch.required_dose_labels(_UnlabelledRule())
                @test_throws ArgumentError ModelSpec(
                    process;
                    interventions = [
                        iso, ct,
                        RingVaccination(
                            leaky_efficacy = 0.5, requires_dose = _UnlabelledRule(),
                            dose_label = :boost
                        ),
                    ],
                    attributes = clinical
                )
            end

            @testset "Boost coverage thins the boosted among the primed" begin
                # Full coverage boosts everyone primed; partial coverage
                # boosts a strict subset. Each run is checked on its own,
                # because the coverage draws shift the rng stream between runs.
                full = RingVaccination(
                    leaky_efficacy = 0.5, requires_dose = :prime,
                    dose_label = :boost
                )
                partial = RingVaccination(
                    leaky_efficacy = 0.5, coverage = 0.5,
                    requires_dose = :prime, dose_label = :boost
                )
                for (boost, boosts_everyone) in ((full, true), (partial, false))
                    states = simulate(
                        ModelSpec(
                            process; interventions = [iso, ct, prime, boost],
                            attributes = clinical
                        ),
                        30; max_cases = 100, rng = StableRNG(9)
                    )
                    primed = sum(
                        count(i -> i.state[:vaccinated_prime], individuals(s))
                            for s in states
                    )
                    boosted = sum(
                        count(i -> i.state[:vaccinated_boost], individuals(s))
                            for s in states
                    )
                    @test primed > 0  # otherwise the test is vacuous
                    for s in states, ind in individuals(s)

                        ind.state[:vaccinated_boost] && @test ind.state[:vaccinated_prime]
                    end
                    boosts_everyone ? (@test boosted == primed) :
                        (@test 0 < boosted < primed)
                end
            end

            @testset "A dose is not given before the dose it requires" begin
                # A mass prime is recorded as soon as its eligibility time is
                # drawn, and on day 60 that time lies after most boosts fall
                # due. Day 20 checks that boosts after the prime still happen.
                n_boosted = 0
                n_early = 0
                for eligibility_time in (60.0, 20.0)
                    mass_prime = MassVaccination(
                        leaky_efficacy = 0.6,
                        eligibility_time = eligibility_time, dose_label = :prime
                    )
                    boost = RingVaccination(
                        leaky_efficacy = 0.5, dose_delay = 7.0,
                        requires_dose = :prime, dose_label = :boost
                    )
                    states = simulate(
                        ModelSpec(
                            process; interventions = [iso, ct, mass_prime, boost],
                            attributes = clinical
                        ),
                        20; max_cases = 300, rng = StableRNG(3)
                    )
                    for s in states, ind in individuals(s)

                        get(ind.state, :vaccinated_boost, false) || continue
                        n_boosted += 1
                        n_early += ind.state[:vaccination_time_boost] <
                            ind.state[:vaccination_time_prime]
                    end
                end
                @test n_boosted > 0  # otherwise the test is vacuous
                @test n_early == 0
            end

            @testset "A dose scheduled before the one it requires is rejected" begin
                # List order is right, but the boost arrives at the trace while
                # the prime does not arrive until 28 days later.
                late_prime = RingVaccination(
                    leaky_efficacy = 0.6, dose_delay = 28.0,
                    dose_label = :prime
                )
                early_boost = RingVaccination(
                    leaky_efficacy = 0.5, dose_delay = 0.0,
                    requires_dose = :prime, dose_label = :boost
                )
                @test_throws ArgumentError ModelSpec(
                    process;
                    interventions = [iso, ct, late_prime, early_boost],
                    attributes = clinical
                )
                # Same instant is allowed: both doses are given at the trace.
                same_instant = RingVaccination(
                    leaky_efficacy = 0.5,
                    requires_dose = :prime, dose_label = :boost
                )
                @test ModelSpec(
                    process;
                    interventions = [iso, ct, prime, same_instant],
                    attributes = clinical
                ) isa ModelSpec
            end

            @testset "A dose listed before the one it requires is rejected" begin
                boost = RingVaccination(
                    leaky_efficacy = 0.5, requires_dose = :prime,
                    dose_label = :boost
                )
                @test_throws ArgumentError ModelSpec(
                    process;
                    interventions = [iso, ct, boost, prime], attributes = clinical
                )
                # Wrapping in `Scheduled` must not hide the requirement.
                @test_throws ArgumentError ModelSpec(
                    process;
                    interventions = [
                        iso, ct, Scheduled(boost; start_time = 10.0),
                        prime,
                    ], attributes = clinical
                )
                @test ModelSpec(
                    process;
                    interventions = [iso, ct, prime, boost],
                    attributes = clinical
                ) isa ModelSpec
            end
        end

        @testset "Post-exposure protection" begin
            iso = Isolation(delay = Exponential(2.0), duration = Inf)
            ct = ContactTracing(
                probability = 0.7,
                delay = Exponential(1.0),
                action = FlagOnly()
            )
            process = BranchingProcess(Poisson(3.0), Exponential(5.0))
            scen(iv, attrs = clinical) = ModelSpec(
                process;
                interventions = iv, attributes = attrs
            )
            post_only(; kwargs...) = RingVaccination(
                leaky_efficacy = 0.0,
                post_exposure_efficacy = 0.9; kwargs...
            )

            @testset "Distributional post_exposure_efficacy and infectiousness_efficacy sample per contact" begin
                # Each dose draws once at vaccination time and stores the
                # result (see `_record_vaccination!`), rather than
                # resampling on every exposure or onward transmission.
                rv = RingVaccination(
                    leaky_efficacy = 0.0,
                    post_exposure_efficacy = Beta(8, 2), infectiousness_efficacy = Beta(8, 2)
                )
                state = simulate(
                    scen([iso, ct, rv]); condition = 50:300,
                    max_cases = 300, rng = StableRNG(11)
                )
                posts = [
                    ind.state[:post_exposure_efficacy]
                        for ind in individuals(state) if is_vaccinated(ind)
                ]
                onwards = [
                    ind.state[:vaccine_draw].infectious
                        for ind in individuals(state) if is_vaccinated(ind)
                ]
                @test !isempty(posts)
                @test all(0 .<= posts .<= 1)
                @test all(0 .<= onwards .<= 1)
                # Variation confirms per-individual sampling rather than a
                # single sample reused across all contacts.
                @test length(unique(posts)) > 5
                @test length(unique(onwards)) > 5
            end

            @testset "post_exposure_efficacy is drawn once per dose" begin
                # Even ids always abort, odd ids never, so the draw each contact
                # kept shows in whether its infection ended.
                rv = RingVaccination(
                    leaky_efficacy = 0.0, delay_to_immunity = 2.0,
                    post_exposure_efficacy = (rng, ind) -> iseven(ind.id) ? 1.0 : 0.0
                )
                rng = StableRNG(11)
                for id in 2:3
                    contact = Individual(id = id, infection_time = 10.0)
                    contact.state[:incubation_period] = 6.0
                    contact.state[:onset_time] = 16.0
                    EpiBranch._record_vaccination!(rv, contact, 12.0, rng)
                    EpiBranch._abort_infection!(rv, contact, 12.0, rng)
                    @test haskey(contact.state, :infection_aborted_time) == iseven(id)
                end
            end

            @testset "infectiousness_efficacy is drawn once per dose" begin
                rv = RingVaccination(
                    leaky_efficacy = 0.0,
                    infectiousness_efficacy = (rng, ind) -> ind.id == 1 ? 0.0 : rand(rng)
                )
                contact = Individual(id = 3, parent_id = 2, infection_time = 6.0)
                # A parent that drew zero gets no onward risk built.
                parent = Individual(id = 1, infection_time = 0.0)
                EpiBranch._record_vaccination!(rv, parent, 4.0, StableRNG(12))
                @test EpiBranch.competing_risk(rv, parent, contact, nothing) === nothing
                parent = Individual(id = 2, infection_time = 0.0)
                EpiBranch._record_vaccination!(rv, parent, 4.0, StableRNG(12))
                drawn = parent.state[:vaccine_draw].infectious
                for _ in 1:3
                    risk = EpiBranch.competing_risk(rv, parent, contact, nothing)
                    @test risk.event_time == 4.0
                    @test risk.block_probability == drawn
                end
            end

            @testset "Scalar post_exposure_efficacy writes no state" begin
                # A scalar is read off the intervention, so the line list gains
                # no column for it.
                rv = RingVaccination(
                    leaky_efficacy = 0.0, post_exposure_efficacy = 0.5
                )
                state = simulate(
                    scen([iso, ct, rv]); condition = 50:300,
                    max_cases = 300, rng = StableRNG(11)
                )
                vaccinated = filter(is_vaccinated, individuals(state))
                @test !isempty(vaccinated)  # otherwise the test is vacuous
                @test !any(ind -> haskey(ind.state, :post_exposure_efficacy), vaccinated)
            end

            # An outbreak with fixed delays. The index case, infected at 0, has
            # onset at 5 and is isolated at 5.5, when both its contacts (infected
            # at 1 or 5) are traced and vaccinated with immediate immunity. Their
            # onsets (6 or 10) come after that, so a certain dose aborts both at
            # 5.5. A contact infected at 1 has contacts of its own at 2, before
            # the abort, or at 6, after it. Only the index tests positive, so a
            # contact could be isolated only through its trace.
            function aborted_outbreak(eligibility = SymptomaticParent())
                model = ModelSpec(
                    BranchingProcess(
                        Dirac(2),
                        DiscreteNonParametric([1.0, 5.0], [0.5, 0.5])
                    );
                    interventions = [
                        Isolation(
                            delay = Dirac(0.5),
                            test_sensitivity = (rng, ind) -> ind.parent_id == 0 ? 1.0 : 0.0, duration = Inf
                        ),
                        ContactTracing(
                            eligibility, ConstantRate(1.0),
                            Dirac(0.0), FlagOnly()
                        ),
                        RingVaccination(leaky_efficacy = 0.0, post_exposure_efficacy = 1.0),
                    ],
                    attributes = clinical_presentation(incubation_period = Dirac(5.0)),
                    progression = [Recovery(delay = Dirac(3.0))]
                )
                # This seed gives the index one contact at each time, and the
                # contact infected at 1 one contact at each of 2 and 6.
                state = simulate(
                    model; max_generations = 2, max_cases = nothing,
                    rng = StableRNG(4)
                )
                cases = filter(is_infected, individuals(state))
                return state, filter(i -> i.generation == 1, cases),
                    filter(i -> i.generation == 2, cases)
            end

            @testset "An aborted infection keeps its earlier transmissions" begin
                state, contacts, grandcontacts = aborted_outbreak()
                @test length(contacts) == 2
                @test all(c -> c.state[:infection_aborted_time] == 5.5, contacts)
                early = filter(c -> c.infection_time == 1.0, contacts)
                @test !isempty(early)
                # Transmission before immunity stands; none follows it.
                @test !isempty(grandcontacts)
                @test all(g -> g.infection_time < 5.5, grandcontacts)
                @test any(individuals(state)) do ind
                    ind.generation == 2 && !is_infected(ind) &&
                        ind.infection_time > 5.5
                end
            end

            @testset "An aborted infection has no onset or outcome" begin
                state, contacts, _ = aborted_outbreak()
                index = individuals(state)[1]
                @test onset_time(index) == 5.0
                @test index.state[:outcome] == :recovered
                for c in contacts
                    @test isnan(onset_time(c))
                    @test !haskey(c.state, :outcome)
                    # Traced before the onset it would have had, but never
                    # isolated because it has no onset.
                    @test is_traced(c)
                    @test !is_isolated(c)
                end
                df = linelist(state)
                aborted_rows = filter(r -> r.generation == 1, df)
                @test all(ismissing, aborted_rows.date_onset)
                @test all(!ismissing, aborted_rows.date_infection_aborted)
                @test size(df, 1) == length(filter(is_infected, individuals(state)))
            end

            @testset "An aborted infection's clinical course ends at the abort" begin
                # Infected at 1 and aborted at 4: whatever a transition is timed
                # from, it stands if it takes effect before 4 and is undone
                # otherwise, along with everything timed from it.
                progression = [
                    Transition(:early, from = :infection, delay = 1.0),
                    Transition(:worse, from = :early, delay = 1.0),
                    Transition(:hospitalised, from = :infection, delay = 6.0),
                    Transition(
                        :died, from = :hospitalised, delay = 1.0,
                        terminal = true
                    ),
                    Reporting(delay = 0.5, from = :early_time),
                    Death(
                        delay = 5.0, probability = 1.0,
                        from = ind -> ind.infection_time
                    ),
                    Recovery(delay = 10.0, from = ind -> ind.infection_time),
                ]
                function course(aborted)
                    state = EpiBranch.new_state(
                        process, progression,
                        EpiBranch.NoAttributes(), StableRNG(1)
                    )
                    ind = Individual(id = 1, infection_time = 1.0)
                    aborted && (ind.state[:infection_aborted_time] = 4.0)
                    EpiBranch.resolve_transitions!(state, ind)
                    return ind.state
                end

                st = course(true)
                @test st[:early] && st[:early_time] == 2.0
                @test st[:worse] && st[:worse_time] == 3.0
                @test st[:reported] && st[:reporting_time] == 2.5
                @test !st[:hospitalised] && st[:hospitalised_time] == Inf
                @test !st[:died] && st[:died_time] == Inf
                @test st[:death_candidate_time] == Inf
                @test st[:recovery_candidate_time] == Inf
                @test !haskey(st, :outcome) && !haskey(st, :outcome_time)

                control = course(false)
                # The unconditional Death occurs at 6.0, before the
                # hospitalisation at 7.0 it is timed independently of;
                # censor_after_outcome! undoes that non-terminal event too,
                # the same "stands only before the outcome" rule as the
                # aborted case above. The :died Transition is itself
                # terminal and exempt from that rule. The earlier Death
                # candidate wins the outcome and owns the :died flag and
                # :died_time.
                @test !control[:hospitalised] && control[:hospitalised_time] == Inf
                @test control[:died] && control[:died_time] == 6.0
                @test control[:outcome] == :died && control[:outcome_time] == 6.0
            end

            @testset "No transition takes effect after an abort in simulation" begin
                progression = [
                    Transition(
                        :hospitalised, from = :infection, delay = Gamma(4, 2),
                        probability = 0.2
                    ),
                    Transition(
                        :died, from = :hospitalised, delay = Gamma(2, 3),
                        probability = 0.5, terminal = true
                    ),
                    Death(delay = LogNormal(2.0, 0.4), probability = 0.1),
                ]
                spec = ModelSpec(
                    process; progression,
                    interventions = [iso, ct, post_only()], attributes = clinical
                )
                results = simulate(spec, 30; max_cases = 300, rng = StableRNG(2))
                aborted = 0
                late = 0
                miscounted = 0
                for s in results
                    for ind in filter(is_infected, individuals(s))
                        t = get(ind.state, :infection_aborted_time, nothing)
                        t === nothing && continue
                        aborted += 1
                        for key in (
                                :hospitalised_time, :died_time,
                                :death_candidate_time, :outcome_time,
                            )
                            get(ind.state, key, Inf) < Inf &&
                                ind.state[key] >= t && (late += 1)
                        end
                    end
                    # Aborted cases stay in the line list and the chain sizes.
                    n_cases = count(is_infected, individuals(s))
                    size(linelist(s), 1) == n_cases &&
                        sum(chain_statistics(s).size) == n_cases || (miscounted += 1)
                end
                @test aborted > 0
                @test late == 0
                @test miscounted == 0
            end

            @testset "An aborted infection seeds no onset-triggered ring" begin
                state, _, grandcontacts = aborted_outbreak(OnSymptomOnset())
                @test !isempty(grandcontacts)
                @test !any(is_traced, grandcontacts)
                @test !any(ind -> isnan(isolation_time(ind)), individuals(state))
            end

            @testset "Protects contacts a pre-exposure dose cannot reach" begin
                # `leaky_efficacy` needs immunity before the exposure, which a dose
                # given at the trace never achieves here; `post_exposure_efficacy`
                # needs immunity before onset, which it often achieves.
                base = simulate(scen([iso, ct]), 400; max_cases = 200, rng = StableRNG(42))
                pre = simulate(
                    scen([iso, ct, RingVaccination(leaky_efficacy = 0.9)]),
                    400; max_cases = 200, rng = StableRNG(42)
                )
                post = simulate(
                    scen([iso, ct, post_only()]),
                    400; max_cases = 200, rng = StableRNG(42)
                )

                @test containment_probability(pre).proportion == containment_probability(base).proportion
                @test containment_probability(post).proportion > containment_probability(base).proportion
            end

            @testset "Aborting protects less than blocking all later transmission" begin
                # An abort removes only what a contact would transmit after its
                # immunity, and only for contacts whose immunity arrives before
                # their onset, so it cannot do much more than blocking all of a
                # vaccinated contact's later transmission.
                containment(rv) = mean(
                    containment_probability(
                        simulate(
                            scen([iso, ct, rv]), 200;
                            max_cases = 200, rng = StableRNG(seed)
                        )
                    ).proportion
                        for seed in 1:5
                )
                onward = containment(RingVaccination(leaky_efficacy = 0.0, infectiousness_efficacy = 0.9))
                @test containment(post_only()) < onward + 0.05
            end

            @testset "A dose that cannot abort leaves the run untouched" begin
                # Incubation periods here average about 5 days, so immunity 100
                # days after the trace never arrives before an onset, and the
                # run should match one without the parameter draw for draw.
                slow(post) = RingVaccination(
                    leaky_efficacy = 0.0,
                    post_exposure_efficacy = post, delay_to_immunity = 100.0
                )
                fingerprint(states) = [
                    (
                        ind.id, ind.infection_time,
                        sort!(
                            [
                                kv
                                    for kv in ind.state
                                    if first(kv) != :_intervention_actions
                            ];
                            by = first
                        ),
                    )
                        for s in states for ind in individuals(s)
                ]
                base = simulate(
                    scen([iso, ct, slow(0.0)]), 100; max_cases = 200,
                    rng = StableRNG(3)
                )
                results = simulate(
                    scen([iso, ct, slow(1.0)]), 100; max_cases = 200,
                    rng = StableRNG(3)
                )
                @test isequal(fingerprint(results), fingerprint(base))
            end

            @testset "The abort races immunity against onset" begin
                rv = RingVaccination(
                    leaky_efficacy = 0.0, post_exposure_efficacy = 1.0,
                    delay_to_immunity = 2.0
                )
                function contact_with(incubation)
                    c = Individual(id = 1, infection_time = 10.0)
                    c.state[:incubation_period] = incubation
                    c.state[:onset_time] = 10.0 + incubation
                    return c
                end
                rng = StableRNG(1)

                # Immunity at 14 beats an onset at 16.
                c = contact_with(6.0)
                EpiBranch._abort_infection!(rv, c, 12.0, rng)
                @test c.state[:infection_aborted_time] == 14.0
                @test isnan(onset_time(c))

                # Onset at 13 comes before immunity at 14.
                c = contact_with(3.0)
                EpiBranch._abort_infection!(rv, c, 12.0, rng)
                @test !haskey(c.state, :infection_aborted_time)
                @test onset_time(c) == 13.0

                # Immunity at 9 precedes the exposure: that is a blocked
                # infection, left to the contact-side risk.
                c = contact_with(6.0)
                EpiBranch._abort_infection!(rv, c, 7.0, rng)
                @test !haskey(c.state, :infection_aborted_time)
                c.state[:vaccinated] = true
                c.state[:vaccination_time] = 7.0
                risk = EpiBranch._contact_risk(rv, c)
                @test risk.event_time == 9.0
                @test risk.block_probability == 1.0

                # No onset to race: asymptomatic contacts are never aborted.
                c = contact_with(NaN)
                EpiBranch._abort_infection!(rv, c, 12.0, rng)
                @test !haskey(c.state, :infection_aborted_time)

                # Only a dose that can matter draws from the rng.
                partial = RingVaccination(
                    leaky_efficacy = 0.0,
                    post_exposure_efficacy = 0.5, delay_to_immunity = 2.0
                )
                r1, r2 = StableRNG(9), StableRNG(9)
                EpiBranch._abort_infection!(partial, contact_with(3.0), 12.0, r1)
                @test rand(r1) == rand(r2)
            end

            @testset "Setting both efficacies warns" begin
                both = RingVaccination(leaky_efficacy = 0.9, post_exposure_efficacy = 0.9)
                @test_logs (:warn, r"both `leaky_efficacy` and `post_exposure_efficacy`") ModelSpec(
                    process; interventions = [iso, ct, both], attributes = clinical
                )
                # Either alone is silent.
                @test_logs ModelSpec(
                    process;
                    interventions = [iso, ct, post_only()], attributes = clinical
                )
                @test_logs ModelSpec(
                    process;
                    interventions = [iso, ct, RingVaccination(leaky_efficacy = 0.9)],
                    attributes = clinical
                )
            end

            @testset "Every combination of risks is returned" begin
                function risks(rv; contact_dosed = true, parent_dosed = true)
                    parent = Individual(id = 1, infection_time = 0.0)
                    contact = Individual(id = 2, parent_id = 1, infection_time = 10.0)
                    for (ind, dosed) in ((contact, contact_dosed), (parent, parent_dosed))
                        ind.state[:vaccinated] = dosed
                        ind.state[:vaccination_time] = dosed ? 2.0 : Inf
                        ind.state[:vaccine_efficacy] = rv.leaky_efficacy
                    end
                    r = EpiBranch.competing_risk(rv, parent, contact, nothing)
                    r === nothing ? 0 : (r isa EpiBranch.Risk ? 1 : length(r))
                end

                susceptibility_only = RingVaccination(leaky_efficacy = 0.5)
                post = post_only()
                onward_only = RingVaccination(leaky_efficacy = 0.0, infectiousness_efficacy = 0.5)
                post_onward = RingVaccination(
                    leaky_efficacy = 0.0,
                    post_exposure_efficacy = 0.5, infectiousness_efficacy = 0.5
                )

                @test risks(susceptibility_only) == 1
                @test risks(post) == 1
                @test risks(post; contact_dosed = false) == 0
                @test risks(onward_only; contact_dosed = false) == 1
                @test risks(RingVaccination(leaky_efficacy = 0.5, infectiousness_efficacy = 0.5)) == 2
                @test risks(post_onward) == 2
                @test risks(post_onward; contact_dosed = false) == 1
                # Efficacy and post-exposure protection share one contact-side
                # block at the same immunity time.
                both = RingVaccination(leaky_efficacy = 0.5, post_exposure_efficacy = 0.5)
                @test risks(both) == 1
                @test risks(post_onward; contact_dosed = false, parent_dosed = false) == 0
            end

            @testset "The engine ends an aborted infection" begin
                parent = Individual(id = 1, infection_time = 0.0)
                contact = Individual(id = 2, parent_id = 1, infection_time = 10.0)
                @test EpiBranch.competing_risk(
                    EpiBranch.AbortedInfection(),
                    parent, contact, nothing
                ) === nothing
                parent.state[:infection_aborted_time] = 4.0
                risk = EpiBranch.competing_risk(
                    EpiBranch.AbortedInfection(),
                    parent, contact, nothing
                )
                @test risk.event_time == 4.0
                @test risk.block_probability == 1.0
            end

            @testset "An aborted infection stays ended after a scheduled dose stops" begin
                # The abort is stored on the case, so the end of its
                # transmission does not depend on whether the ring vaccination
                # that recorded it is still active.
                scheduled = Scheduled(post_only(); end_time = 15.0)
                results = simulate(
                    scen([iso, ct, scheduled]), 100;
                    max_cases = 300, rng = StableRNG(1)
                )
                aborted = 0
                after_abort = 0
                for s in results
                    for ind in filter(is_infected, individuals(s))
                        t = get(ind.state, :infection_aborted_time, nothing)
                        t === nothing && continue
                        aborted += 1
                        after_abort += count(ind.secondary_case_ids) do id
                            child = individuals(s)[id]
                            is_infected(child) && child.infection_time >= t
                        end
                    end
                end
                @test aborted > 0
                @test after_abort == 0
            end

            @testset "Requires an incubation period" begin
                @test :incubation_period in EpiBranch.required_fields(post_only())
                @test :incubation_period ∉
                    EpiBranch.required_fields(RingVaccination(leaky_efficacy = 0.9))
            end
        end

        @testset "Onward protection blocks next-generation transmission" begin
            # With infectiousness_efficacy = 1.0 and delay_to_immunity = 0.0,
            # any infected child of a vaccinated parent must have been
            # infected strictly before the parent's vaccination time
            # (i.e. before the parent was even traced/isolated) — once
            # the parent's immunity is in place the onward risk is
            # certain to block.
            iso = Isolation(delay = Exponential(0.5), duration = Inf)
            ct = ContactTracing(
                probability = 1.0, delay = Exponential(0.5),
                action = Quarantine(duration = Inf)
            )
            rv = RingVaccination(
                leaky_efficacy = 0.0, infectiousness_efficacy = 1.0,
                delay_to_immunity = 0.0
            )

            saw_blocked_chain = false
            for seed in 1:5
                state = simulate(
                    ModelSpec(
                        BranchingProcess(Poisson(3.0), Exponential(5.0));
                        interventions = [iso, ct, rv], attributes = clinical
                    );
                    max_cases = 500, rng = StableRNG(seed)
                )
                by_id = Dict(ind.id => ind for ind in individuals(state))
                for child in individuals(state)
                    child.parent_id == 0 && continue
                    is_infected(child) || continue
                    parent = by_id[child.parent_id]
                    if is_vaccinated(parent)
                        saw_blocked_chain = true
                        @test child.infection_time < parent.state[:vaccination_time]
                    end
                end
            end
            @test saw_blocked_chain  # otherwise the test is vacuous
        end

        @testset "Onward protection default is no-op" begin
            # infectiousness_efficacy = 0.0 (the default) returns no onward risk,
            # so a parent's vaccination state cannot affect their onward
            # transmission. Compare against a deterministic baseline:
            # with only the susceptibility risk in play, the simulation
            # should be bit-identical to the previous behaviour for the
            # same seed.
            iso = Isolation(delay = Exponential(1.0), duration = Inf)
            ct = ContactTracing(
                probability = 1.0, delay = Exponential(0.5),
                action = Quarantine(duration = Inf)
            )
            rv = RingVaccination(leaky_efficacy = 0.9)  # default infectiousness_efficacy

            rng1 = StableRNG(42)
            results_default = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(3.0), Exponential(5.0));
                    interventions = [iso, ct, rv], attributes = clinical
                ),
                100; max_cases = 200, rng = rng1
            )

            # Explicit infectiousness_efficacy = 0.0 should reproduce the same
            # outcome with the same seed (no extra rng draws).
            rv_explicit = RingVaccination(leaky_efficacy = 0.9, infectiousness_efficacy = 0.0)
            rng2 = StableRNG(42)
            results_explicit = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(3.0), Exponential(5.0));
                    interventions = [iso, ct, rv_explicit], attributes = clinical
                ),
                100;
                max_cases = 200,
                rng = rng2
            )

            @test [s.cumulative_cases for s in results_default] ==
                [s.cumulative_cases for s in results_explicit]
        end

        @testset "Disease protection" begin
            @testset "Recorded alongside the other per-dose state" begin
                rv = RingVaccination(
                    leaky_efficacy = 0.0, disease_efficacy = (died = 0.4,),
                    delay_to_immunity = 5.0
                )
                contact = Individual(id = 2, parent_id = 1, infection_time = 10.0)
                EpiBranch._record_vaccination!(rv, contact, 3.0, StableRNG(1))
                @test contact.state[:disease_efficacy] == (died = 0.4,)
                @test immunity_time(contact) == 8.0
                @test disease_efficacy(contact, :died) == 0.4
            end

            @testset "Unvaccinated individuals carry no disease protection" begin
                ind = Individual(id = 1, infection_time = 0.0)
                @test disease_efficacy(ind, :died) == 0.0
                @test immunity_time(ind) == Inf
            end

            @testset "Lowers deaths without changing case counts" begin
                # A vaccine with leaky_efficacy = 0.0 leaves transmission untouched;
                # disease_efficacy = (died = 1.0,) fully protects anyone whose immunity
                # has developed by their own onset from the (otherwise
                # certain) death drawn below. That death comes at onset, so
                # each case is detected post mortem, which the eligibility
                # records for tracing to reach its contacts.
                iso = Isolation(
                    delay = Exponential(1.0),
                    eligibility = _DetectAfterOutcome(), duration = Inf
                )
                ct = ContactTracing(
                    probability = 1.0, delay = Exponential(0.5),
                    action = Quarantine(duration = Inf)
                )
                progression = [
                    Death(
                        delay = 0.0,
                        probability = 1.0
                    ),
                ]
                scen(rv) = ModelSpec(
                    BranchingProcess(Poisson(3.0), Exponential(5.0));
                    interventions = [iso, ct, rv], attributes = clinical,
                    progression = progression
                )
                died(ind) = get(ind.state, :outcome, nothing) === :died

                rv_protected = RingVaccination(
                    leaky_efficacy = 0.0, disease_efficacy = (died = 1.0,),
                    delay_to_immunity = 0.0
                )
                results_protected = simulate(
                    scen(rv_protected), 50;
                    max_cases = 200, rng = StableRNG(42)
                )

                rv_unprotected = RingVaccination(
                    leaky_efficacy = 0.0, disease_efficacy = (died = 0.0,),
                    delay_to_immunity = 0.0
                )
                results_unprotected = simulate(
                    scen(rv_unprotected), 50;
                    max_cases = 200, rng = StableRNG(42)
                )

                # Case counts are bit-identical: disease_efficacy does not
                # touch transmission.
                @test [s.cumulative_cases for s in results_protected] ==
                    [s.cumulative_cases for s in results_unprotected]

                n_vaccinated = sum(
                    count(is_vaccinated, individuals(s))
                        for s in results_protected
                )
                n_died_protected = sum(
                    count(died, individuals(s))
                        for s in results_protected
                )
                n_died_unprotected = sum(
                    count(died, individuals(s))
                        for s in results_unprotected
                )

                @test n_vaccinated > 0  # otherwise the test is vacuous
                @test n_died_protected < n_died_unprotected
                # Anyone whose immunity arrived before their own onset is
                # fully protected (disease_efficacy = (died = 1.0,)).
                @test all(results_protected) do s
                    all(individuals(s)) do ind
                        immunity_time(ind) > onset_time(ind) || !died(ind)
                    end
                end
            end

            @testset "Immunity arriving after the outcome confers no protection" begin
                # delay_to_immunity is long enough that immunity never
                # develops before onset, so the `died` entry must leave
                # every death exactly as if the dose were never given. Death
                # comes at onset, so detection is post mortem.
                iso = Isolation(
                    delay = Exponential(1.0),
                    eligibility = _DetectAfterOutcome(), duration = Inf
                )
                ct = ContactTracing(
                    probability = 1.0, delay = Exponential(0.5),
                    action = Quarantine(duration = Inf)
                )
                progression = [
                    Death(
                        delay = 0.0,
                        probability = 1.0
                    ),
                ]
                scen(rv) = ModelSpec(
                    BranchingProcess(Poisson(3.0), Exponential(5.0));
                    interventions = [iso, ct, rv], attributes = clinical,
                    progression = progression
                )
                died(ind) = get(ind.state, :outcome, nothing) === :died

                rv_late = RingVaccination(
                    leaky_efficacy = 0.0, disease_efficacy = (died = 1.0,),
                    delay_to_immunity = 1.0e6
                )
                results_late = simulate(
                    scen(rv_late), 50;
                    max_cases = 200, rng = StableRNG(42)
                )

                rv_none = RingVaccination(
                    leaky_efficacy = 0.0, disease_efficacy = (died = 0.0,),
                    delay_to_immunity = 1.0e6
                )
                results_none = simulate(
                    scen(rv_none), 50;
                    max_cases = 200, rng = StableRNG(42)
                )

                n_vaccinated = sum(
                    count(is_vaccinated, individuals(s))
                        for s in results_late
                )
                n_died_late = sum(count(died, individuals(s)) for s in results_late)
                n_died_none = sum(count(died, individuals(s)) for s in results_none)

                @test n_vaccinated > 0  # otherwise the test is vacuous
                @test n_died_late == n_died_none
            end

            @testset "Composes with a per-individual base probability" begin
                # The `died` entry multiplies whatever base probability the Death
                # transition computes, so it composes with an age-conditional
                # CFR without the transition reading the vaccine.
                ind_high = Individual(
                    id = 1, infection_time = 0.0,
                    state = Dict{Symbol, Any}(:onset_time => 5.0, :age => 85)
                )
                ind_low = Individual(
                    id = 2, infection_time = 0.0,
                    state = Dict{Symbol, Any}(:onset_time => 5.0, :age => 20)
                )
                rv = RingVaccination(
                    leaky_efficacy = 0.0, disease_efficacy = (died = 0.5,),
                    delay_to_immunity = 0.0
                )
                for ind in (ind_high, ind_low)
                    EpiBranch._record_vaccination!(rv, ind, 0.0, StableRNG(1))
                end
                base(ind) = ind.state[:age] >= 80 ? 0.3 : 0.02
                cfr(ind) = EpiBranch.sample_value(
                    EpiBranch._gated((rng, i) -> base(i), ind, :died, onset_time(ind)), StableRNG(1), ind
                )
                @test cfr(ind_high) ≈ 0.15
                @test cfr(ind_low) ≈ 0.01
            end
        end
    end

    @testset "Contact tracing without quarantine" begin
        rng = StableRNG(42)
        iso = Isolation(delay = Exponential(1.0), duration = Inf)
        ct = ContactTracing(
            probability = 1.0, delay = Exponential(1.0),
            action = FlagOnly()
        )

        state = simulate(
            ModelSpec(
                BranchingProcess(Poisson(2.0), Exponential(5.0));
                interventions = [iso, ct], attributes = clinical
            );
            max_cases = 50, rng = rng
        )

        n_traced = count(is_traced, individuals(state))
        if n_traced > 0
            # Traced contacts should not be quarantined
            traced = filter(is_traced, individuals(state))
            @test !any(is_quarantined, traced)
        end
    end

    @testset "is_vaccinated respects dose_label namespacing" begin
        ind = Individual(id = 1, state = Dict{Symbol, Any}(:vaccinated_boost => true))
        @test is_vaccinated(ind; dose_label = :boost)
        @test !is_vaccinated(ind)                       # default label is unset
        @test !is_vaccinated(ind; dose_label = :prime)
    end

    @testset "RingVaccination doses contacts under FlagOnly tracing" begin
        # FlagOnly writes :_traced_isolation_time, not :isolation_time. Ring
        # vaccination keys on the trace-driven isolation time, so it must still
        # dose the contact (it silently no-op'd before, when tracing only flagged).
        iso = Isolation(delay = Exponential(1.0), duration = Inf)
        ct = ContactTracing(
            probability = 1.0,
            delay = Exponential(0.5), action = FlagOnly()
        )
        rv = RingVaccination(leaky_efficacy = 0.8)
        state = simulate(
            ModelSpec(
                BranchingProcess(Poisson(3.0), Exponential(5.0));
                interventions = [iso, ct, rv], attributes = clinical
            );
            max_cases = 300, rng = StableRNG(3)
        )
        # Contacts were flagged (not quarantined) and then ring-vaccinated.
        @test any(ind -> is_traced(ind) && !is_quarantined(ind), individuals(state))
        @test count(is_vaccinated, individuals(state)) > 0
    end

    @testset "Traced test-negative contacts isolate via tracing pathway" begin
        # With test_sensitivity < 1 and FlagOnly tracing, test-negative
        # contacts must still be isolated via the tracing pathway:
        # Isolation::resolve_individual must not discard
        # _traced_isolation_time for them, or 1 − test_sensitivity of cases
        # would never isolate even when traced.
        #
        # Filter to the cases, which are the people `resolve_individual!` ran on.
        rng = StableRNG(20260601)
        iso = Isolation(delay = Exponential(1.0), test_sensitivity = 0.4, duration = Inf)
        ct = ContactTracing(
            probability = 1.0, delay = Exponential(1.0),
            action = FlagOnly()
        )

        state = simulate(
            ModelSpec(
                BranchingProcess(Poisson(3.0), Exponential(5.0));
                interventions = [iso, ct], attributes = clinical
            );
            max_cases = 500, rng = rng
        )

        resolved = filter(is_infected, individuals(state))
        traced_symptomatic = filter(
            ind -> is_traced(ind) && !is_asymptomatic(ind),
            resolved
        )
        @test !isempty(traced_symptomatic)
        @test all(is_isolated, traced_symptomatic)

        traced_test_negative = filter(
            ind -> !is_test_positive(ind), traced_symptomatic
        )
        @test !isempty(traced_test_negative)
        @test all(is_isolated, traced_test_negative)
    end

    @testset "Scheduled interventions" begin
        @testset "start_time delays activation" begin
            # Compare scheduled (late start) vs always-on — scheduled should contain less
            rng1 = StableRNG(42)
            iso_late = Scheduled(Isolation(delay = Exponential(1.0), duration = Inf); start_time = 20.0)
            results_late = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(3.0), Exponential(5.0));
                    interventions = [iso_late], attributes = clinical
                ),
                100; max_cases = 200, rng = rng1
            )

            rng2 = StableRNG(42)
            iso_always = Isolation(delay = Exponential(1.0), duration = Inf)
            results_always = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(3.0), Exponential(5.0));
                    interventions = [iso_always], attributes = clinical
                ),
                100; max_cases = 200, rng = rng2
            )

            @test containment_probability(results_always).proportion >=
                containment_probability(results_late).proportion

            # Fields should still be initialised on all individuals
            state = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(3.0), Exponential(5.0));
                    interventions = [iso_late], attributes = clinical
                );
                max_cases = 50, rng = StableRNG(99)
            )
            for ind in individuals(state)
                @test haskey(ind.state, :isolated)
            end
        end

        @testset "start_after_cases delays activation" begin
            iso = Scheduled(Isolation(delay = Exponential(0.5), duration = Inf); start_after_cases = 20)

            rng1 = StableRNG(42)
            results_scheduled = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(3.0), Exponential(5.0));
                    interventions = [iso], attributes = clinical
                ),
                100; max_cases = 200, rng = rng1
            )

            # Compare with always-on isolation — scheduled should contain less
            rng2 = StableRNG(42)
            iso_always = Isolation(delay = Exponential(0.5), duration = Inf)
            results_always = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(3.0), Exponential(5.0));
                    interventions = [iso_always], attributes = clinical
                ),
                100; max_cases = 200, rng = rng2
            )

            @test containment_probability(results_always).proportion >=
                containment_probability(results_scheduled).proportion
        end

        @testset "Infections and ReportedCases triggers" begin
            inds = [Individual(id = i) for i in 1:5]
            state = SimulationState(
                inds, Int[], 0, StableRNG(1), 3, false, nothing, 10.0, nothing,
                AbstractClinicalTransition[]
            )

            # `Infections` reads the running case count directly, exactly as
            # `start_after_cases` does.
            @test EpiBranch.is_triggered!(Infections(3), state)
            @test !EpiBranch.is_triggered!(Infections(4), state)
            @test !EpiBranch.trigger_can_lapse(Infections(3))

            # A threshold of zero is met before any report exists, as
            # `Infections(0)` is, rather than waiting for a first report.
            @test EpiBranch.is_triggered!(ReportedCases(0), state)
            @test EpiBranch.is_triggered!(Infections(0), state)

            # Reports are counted from what `Reporting` draws, so they are
            # drawn through it here: each case is infected at time 0 and
            # reported `t` days later, or never.
            report!(ind, t) = EpiBranch.resolve_individual!(
                Reporting(delay = t, from = :infection), ind, state
            )
            # Two reports dated at or before the clock (10.0), one dated after
            # it, and one case never reported.
            report!(inds[1], 2.0)
            report!(inds[2], 9.0)
            report!(inds[3], 15.0)
            EpiBranch.resolve_individual!(
                Reporting(delay = 1.0, probability = 0.0, from = :infection),
                inds[4], state
            )

            @test EpiBranch.is_triggered!(ReportedCases(2), state)
            @test !EpiBranch.is_triggered!(ReportedCases(3), state)
            # Moving the clock brings the later report into the count.
            state.max_infection_time = 20.0
            @test EpiBranch.is_triggered!(ReportedCases(3), state)
            state.max_infection_time = 10.0
            @test !EpiBranch.is_triggered!(ReportedCases(3), state)
            # A report made before a reinfection is archived with its
            # episode, and the health system has still made it, so it counts
            # once, whether the live state still shows it or the new
            # infection has cleared it.
            EpiBranch.close_episode!(inds[1], EpiBranch.InfectionEpisode(inds[1]))
            @test EpiBranch.is_triggered!(ReportedCases(2), state)
            @test !EpiBranch.is_triggered!(ReportedCases(3), state)
            EpiBranch.initialise_individual!(Reporting(delay = 1.0), inds[1], state)
            @test EpiBranch.is_triggered!(ReportedCases(2), state)
            @test !EpiBranch.is_triggered!(ReportedCases(3), state)
            # The new episode's own report is a second one for the host.
            report!(inds[1], 3.0)
            @test EpiBranch.is_triggered!(ReportedCases(3), state)
            @test !EpiBranch.is_triggered!(ReportedCases(4), state)
            # Reports already due stay due, so the gate holds once it opens
            # and the schedule it starts cannot close.
            @test !EpiBranch.trigger_can_lapse(ReportedCases(2))

            # A report due after the case has died is still made, because
            # no outcome cancels a report.
            progression = AbstractClinicalTransition[
                Reporting(delay = 4.0, from = :infection),
                Death(delay = 1.0, probability = 1.0, from = :infection),
            ]
            state.transitions = progression
            EpiBranch.resolve_transitions!(state, inds[5])
            @test inds[5].state[:reported]
            @test EpiBranch.is_triggered!(ReportedCases(4), state)
            @test !EpiBranch.is_triggered!(ReportedCases(5), state)
            state.max_infection_time = 20.0
            @test EpiBranch.is_triggered!(ReportedCases(5), state)
            @test !EpiBranch.is_triggered!(ReportedCases(6), state)
            state.max_infection_time = 10.0

            # A `:reported` flag from anywhere else is not a report this
            # trigger counts. An observation model sets one after the
            # simulation, so a trigger never meets it mid-run.
            inds[4].state[:reported] = true
            inds[4].state[:reporting_time] = 1.0
            @test !EpiBranch.is_triggered!(ReportedCases(5), state)

            # The first count builds the log from the reports the population
            # already holds, archived episodes included. A host reinfected
            # since its report shows it twice until the new infection clears
            # the live one, and it counts once.
            fresh = [Individual(id = i) for i in 1:3]
            for (ind, t) in zip(fresh, (2.0, 9.0, 15.0))
                ind.state[:reported] = true
                ind.state[:reporting_time] = t
            end
            EpiBranch.close_episode!(fresh[1], EpiBranch.InfectionEpisode(fresh[1]))
            fresh_state = SimulationState(
                fresh, Int[], 0, StableRNG(1), 3, false, nothing, 10.0, nothing,
                AbstractClinicalTransition[]
            )
            @test EpiBranch.is_triggered!(ReportedCases(2), fresh_state)
            @test !EpiBranch.is_triggered!(ReportedCases(3), fresh_state)

            # A user's own trigger is conservatively assumed able to lapse,
            # exactly as an opaque `Scheduled` predicate is.
            @test EpiBranch.trigger_can_lapse(_AlwaysOpenTrigger())
        end

        @testset "opened_at and After" begin
            # `Infections(n)` opens at the n-th smallest infection time,
            # whatever order individuals hold in `state.individuals` and
            # whatever their own id; an uninfected contact's time does not
            # count.
            inds = [
                Individual(id = 1, infection_time = 5.0),
                Individual(id = 2, infection_time = 1.0),
                Individual(id = 3, infection_time = 3.0),
                Individual(
                    id = 4, infection_time = 2.0,
                    state = Dict{Symbol, Any}(:infected => false)
                ),
            ]
            state = SimulationState(
                inds, Int[], 0, StableRNG(1), 3, false, nothing, 10.0, nothing,
                AbstractClinicalTransition[]
            )
            @test EpiBranch.opened_at(Infections(1), state) == 1.0
            @test EpiBranch.opened_at(Infections(2), state) == 3.0
            @test EpiBranch.opened_at(Infections(3), state) == 5.0
            @test EpiBranch.opened_at(Infections(4), state) === nothing

            # The default, for a trigger that names nothing, is `nothing`.
            @test EpiBranch.opened_at(_AlwaysOpenTrigger(), state) === nothing

            # A reinfected host's earlier episode counts alongside its
            # current infection, giving the population one more infection
            # than it has individuals. A fresh state, rather than mutating
            # `inds`, keeps this independent of the cache `Infections`
            # already filled above for the same `n`.
            reinfected = Individual(id = 1, infection_time = 5.0)
            EpiBranch.close_episode!(reinfected, EpiBranch.InfectionEpisode(reinfected))
            reinfected.infection_time = 8.0
            reinfection_state = SimulationState(
                [reinfected], Int[], 0, StableRNG(1), 1, false, nothing, 10.0, nothing,
                AbstractClinicalTransition[]
            )
            @test EpiBranch.opened_at(Infections(1), reinfection_state) == 5.0
            @test EpiBranch.opened_at(Infections(2), reinfection_state) == 8.0
            @test EpiBranch.opened_at(Infections(3), reinfection_state) === nothing

            # `ReportedCases` answers from the report log's own n-th date,
            # not from a count against the current clock.
            report_inds = [Individual(id = i) for i in 1:3]
            report_state = SimulationState(
                report_inds, Int[], 0, StableRNG(1), 3, false, nothing, 10.0, nothing,
                AbstractClinicalTransition[]
            )
            for (ind, t) in zip(report_inds, (2.0, 9.0, 15.0))
                EpiBranch.resolve_individual!(
                    Reporting(delay = t, from = :infection), ind, report_state
                )
            end
            @test EpiBranch.opened_at(ReportedCases(1), report_state) == 2.0
            @test EpiBranch.opened_at(ReportedCases(2), report_state) == 9.0
            # The third report falls due only after the current clock
            # (10.0), but `opened_at` answers from its own date regardless.
            @test EpiBranch.opened_at(ReportedCases(3), report_state) == 15.0
            @test EpiBranch.opened_at(ReportedCases(4), report_state) === nothing

            # `After` refuses a trigger that cannot say when it opened.
            @test_throws ArgumentError After(_AlwaysOpenTrigger(), 7.0)

            after = After(ReportedCases(2), 7.0)
            @test EpiBranch.trigger_can_lapse(after) ==
                EpiBranch.trigger_can_lapse(ReportedCases(2))
            @test EpiBranch.required_transitions(after) ==
                EpiBranch.required_transitions(ReportedCases(2))
            @test EpiBranch.required_fields(after) ==
                EpiBranch.required_fields(ReportedCases(2))
            @test EpiBranch.opened_at(after, report_state) == 16.0

            report_state.max_infection_time = 15.9
            @test !EpiBranch.is_triggered!(after, report_state)
            report_state.max_infection_time = 16.0
            @test EpiBranch.is_triggered!(after, report_state)
        end

        @testset "a trigger names the transitions it needs" begin
            # The keys a trigger reads are written by the progression, so a
            # model without the transition leaves the gate shut for the whole
            # run. `ModelSpec` asks the trigger and warns.
            bp = BranchingProcess(
                Infectiousness(Poisson(1.5); kernel = Exponential(5.0), until = (:recovered,))
            )
            iso = Isolation(delay = Exponential(2.0), duration = Inf)
            no_report = [Recovery(delay = Exponential(5.0))]
            with_report = [
                Reporting(delay = Exponential(2.0), probability = 0.5),
                Recovery(delay = Exponential(5.0)),
            ]

            @test EpiBranch.required_transitions(ReportedCases(5)) == (Reporting,)
            @test EpiBranch.required_transitions(Infections(5)) == ()
            @test EpiBranch.required_transitions(_AlwaysOpenTrigger()) == ()
            # `ReportedCases(0)` opens before any report exists, so it needs
            # no `Reporting` and must not be warned about.
            @test EpiBranch.required_transitions(ReportedCases(0)) == ()

            @test_logs (:warn, r"ReportedCases needs a Reporting transition") match_mode = :any ModelSpec(
                bp; progression = no_report,
                interventions = [Scheduled(iso; start_after = ReportedCases(5))],
                attributes = clinical
            )
            # Silent once the model holds it, and silent for a trigger that
            # needs nothing, including the `start_after_cases` shorthand.
            @test_logs ModelSpec(
                bp; progression = with_report,
                interventions = [Scheduled(iso; start_after = ReportedCases(5))],
                attributes = clinical
            )
            @test_logs ModelSpec(
                bp; progression = no_report,
                interventions = [Scheduled(iso; start_after = Infections(5))],
                attributes = clinical
            )
            @test_logs ModelSpec(
                bp; progression = no_report,
                interventions = [Scheduled(iso; start_after_cases = 5)],
                attributes = clinical
            )
            # A threshold of nought opens at once, whatever the progression
            # holds, so the warning that the schedule never opens would be
            # false.
            @test_logs ModelSpec(
                bp; progression = no_report,
                interventions = [Scheduled(iso; start_after = ReportedCases(0))],
                attributes = clinical
            )
            # Found through a wrapper around the schedule.
            @test_logs (:warn, r"ReportedCases needs a Reporting transition") match_mode = :any ModelSpec(
                bp; progression = no_report,
                interventions = [
                    CapacityConstrained(
                        Scheduled(iso; start_after = ReportedCases(5));
                        budget_per_period = 5
                    ),
                ],
                attributes = clinical
            )
        end

        @testset "start_after = ReportedCases and start_after_cases agree reading the same clock" begin
            # With every case reported at its own infection time, the two
            # triggers count the same thing when asked about the same `now`:
            # ten reports due by `now` is the same fact as ten cumulative
            # cases by `now`. (The two can still open at different cases in a
            # full simulation, because `cumulative_cases` is a generation
            # rank and `ReportedCases` a true clock reading, which disagree
            # whenever a case of an earlier generation is infected later than
            # one of a following generation.)
            inds = [Individual(id = i, infection_time = Float64(i)) for i in 1:12]
            for ind in inds
                ind.state[:reported] = true
                ind.state[:reporting_time] = ind.infection_time
            end
            state = SimulationState(
                inds, Int[], 0, StableRNG(1), 0, false, nothing, 0.0, nothing,
                AbstractClinicalTransition[]
            )
            iso = Isolation(delay = Dirac(0.0), duration = Inf)
            by_cases = Scheduled(iso; start_after_cases = 10)
            by_reports = Scheduled(iso; start_after = ReportedCases(10))
            for i in 1:12
                state.max_infection_time = Float64(i)
                state.cumulative_cases = i
                @test EpiBranch.is_active(by_cases, state) ==
                    EpiBranch.is_active(by_reports, state)
            end
        end

        @testset "a trigger names the fields it reads" begin
            iso = Isolation(delay = Exponential(2.0), duration = Inf)

            # The default declares nothing, as `_AlwaysOpenTrigger` does.
            @test EpiBranch.required_fields(_AlwaysOpenTrigger()) == Symbol[]
            @test EpiBranch.required_fields(_AgeTrigger()) == [:age]

            # `Scheduled` adds the trigger's fields to the wrapped
            # intervention's own, so `_validate_required_fields` catches a
            # model missing either.
            scheduled = Scheduled(iso; start_after = _AgeTrigger())
            @test :age in EpiBranch.required_fields(scheduled)
            @test issubset(EpiBranch.required_fields(iso), EpiBranch.required_fields(scheduled))

            # No trigger: forwards plainly to the wrapped intervention.
            @test EpiBranch.required_fields(Scheduled(iso; start_time = 0.0)) ==
                EpiBranch.required_fields(iso)

            # Found through a wrapper around the schedule.
            capped = CapacityConstrained(scheduled; budget_per_period = 5)
            @test :age in EpiBranch.required_fields(capped)
        end

        @testset "start_after reaches a case resolved before it, once its own action falls inside" begin
            # As with `start_time`, a case can be resolved while the trigger
            # is still shut and still be isolated: `_reset_unless_in_schedule!`
            # checks the trigger again at the isolation's own time, by when
            # another case's report may have brought it open.
            iso = Scheduled(
                Isolation(delay = Dirac(0.0), duration = Inf);
                start_after = ReportedCases(1)
            )
            ind = Individual(id = 1, infection_time = 0.0)
            ind.state[:onset_time] = 5.0
            ind.state[:asymptomatic] = false
            ind.state[:test_positive] = true
            other = Individual(id = 2, infection_time = 0.0)
            other.state[:reported] = true
            other.state[:reporting_time] = 3.0 # between ind's infection and its own isolation
            state = SimulationState(
                [ind, other], Int[], 0, StableRNG(1), 0, false, nothing, 0.0, nothing,
                AbstractClinicalTransition[]
            )
            state.max_infection_time = ind.infection_time
            EpiBranch.resolve_individual!(iso, ind, state)
            @test is_isolated(ind)
            @test isolation_time(ind) == 5.0
        end

        @testset "start_after = ReportedCases delays activation past Infections" begin
            # Only a fifth of cases are ever reported, each after a delay: a
            # report-gated schedule opens later than a case-gated one and
            # isolates a smaller share of the cases. The share is the measure,
            # not the count: a schedule that opens later controls less, so its
            # outbreaks are larger and can carry more isolations in total.
            progression = [
                Reporting(delay = Exponential(2.0), probability = 0.2),
                Recovery(delay = Exponential(5.0)),
            ]
            iso = Isolation(delay = Dirac(0.0), duration = Inf)
            function isolated_share(trigger)
                results = simulate(
                    ModelSpec(
                        BranchingProcess(NegBin(2.0, 0.5), Exponential(5.0));
                        progression, attributes = clinical,
                        interventions = [Scheduled(iso; start_after = trigger)]
                    ),
                    50; max_cases = 300, rng = StableRNG(3)
                )
                isolated = sum(s -> count(is_isolated, individuals(s)), results)
                return isolated / sum(s -> length(individuals(s)), results)
            end
            # 0.36 of cases isolated against 0.47 over these 50 outbreaks.
            @test isolated_share(ReportedCases(20)) < isolated_share(Infections(20))

            # The reason: at the moment `Infections(n)` opens (the n'th
            # infection's own time), fewer than `n` reports are dated by that
            # clock yet.
            state = simulate(
                ModelSpec(
                    BranchingProcess(NegBin(2.0, 0.5), Exponential(5.0));
                    progression, attributes = clinical
                );
                max_cases = 300, rng = StableRNG(3)
            )
            n = 10
            infection_times = sort(
                [ind.infection_time for ind in individuals(state) if is_infected(ind)]
            )
            @test length(infection_times) >= n
            reported_due = count(
                ind -> get(ind.state, :reporting_time, Inf) <= infection_times[n],
                individuals(state)
            )
            @test reported_due < n
        end

        @testset "custom predicate" begin
            iso = Scheduled(
                Isolation(delay = Exponential(1.0), duration = Inf),
                state -> state.current_generation >= 3
            )

            state = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(3.0), Exponential(5.0));
                    interventions = [iso], attributes = clinical
                );
                max_cases = 100, rng = StableRNG(42)
            )

            # Verify the intervention ran without errors and fields exist
            for ind in individuals(state)
                @test haskey(ind.state, :isolated)
            end
        end

        @testset "end_time deactivates" begin
            # Active only in a short window
            iso = Scheduled(
                Isolation(delay = Exponential(0.5), duration = Inf);
                start_time = 5.0, end_time = 10.0
            )

            state = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(3.0), Exponential(5.0));
                    interventions = [iso], attributes = clinical
                );
                max_cases = 100, rng = StableRNG(42)
            )

            # Late individuals should not be isolated
            late = filter(i -> is_infected(i) && i.infection_time > 15.0, individuals(state))
            if !isempty(late)
                @test !any(is_isolated, late)
            end
        end

        @testset "mixed Scheduled and always-on" begin
            iso = Isolation(delay = Exponential(1.0), duration = Inf)
            ct = Scheduled(
                ContactTracing(
                    probability = 0.5, delay = Exponential(1.0),
                    action = Quarantine(duration = Inf)
                );
                start_after_cases = 10
            )

            state = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(3.0), Exponential(5.0));
                    interventions = [iso, ct], attributes = clinical
                );
                max_cases = 50, rng = StableRNG(42)
            )

            # All individuals should have both isolation and tracing fields
            for ind in individuals(state)
                @test haskey(ind.state, :isolated)
                @test haskey(ind.state, :traced)
            end
        end

        @testset "filters on action time not infection time" begin
            iso = Scheduled(Isolation(delay = Exponential(0.1), duration = Inf); start_time = 15.0)

            state = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(3.0), Exponential(5.0));
                    interventions = [iso], attributes = clinical
                );
                max_cases = 200, rng = StableRNG(42)
            )

            # No individual should be isolated with isolation_time < 15.0
            for ind in individuals(state)
                if is_isolated(ind)
                    @test isolation_time(ind) >= 15.0
                end
            end
        end

        @testset "start_time reaches a case infected before it, once its own isolation falls inside" begin
            # Isolation that starts on day 10 must still reach someone
            # infected on day 8 who develops symptoms on day 12: the case
            # itself predates the policy, but its own isolation does not.
            iso = Scheduled(
                Isolation(delay = Dirac(0.0), duration = Inf);
                start_time = 10.0
            )
            ind = Individual(id = 1, infection_time = 8.0)
            ind.state[:onset_time] = 12.0
            ind.state[:asymptomatic] = false
            ind.state[:test_positive] = true
            state = SimulationState(
                [ind], Int[], 0, StableRNG(1), 0, false, nothing, 0.0, nothing,
                AbstractClinicalTransition[]
            )
            state.max_infection_time = ind.infection_time
            EpiBranch.resolve_individual!(iso, ind, state)
            @test is_isolated(ind)
            @test isolation_time(ind) == 12.0
        end

        @testset "start_time reaches a contact traced before it, once the trace falls inside" begin
            # The same check applies to tracing: the infector's own clock
            # predates the policy, but the contact's own trace, after the
            # tracing delay, does not.
            ct = Scheduled(
                ContactTracing(TraceEveryone(), 1.0, Dirac(7.0), Quarantine(duration = Inf));
                start_time = 10.0
            )
            infector = Individual(id = 1, infection_time = 1.0)
            infector.state[:infected] = true
            infector.state[:onset_time] = 2.0
            set_isolated!(infector, 4.0; release_time = Inf)
            contact = Individual(id = 2, infection_time = 1.0)
            state = SimulationState(
                [infector, contact], Int[], 0, StableRNG(1), 0, false, nothing, 0.0, nothing,
                AbstractClinicalTransition[]
            )
            EpiBranch.initialise_individual!(ct, contact, state)
            state.max_infection_time = infector.infection_time
            EpiBranch.trace_contacts!(ct, state, infector, [contact])
            @test is_traced(contact)
            @test isolation_time(contact) == 11.0 # infector's isolation (4.0) plus the 7-day delay
        end

        @testset "requires at least one condition" begin
            iso = Isolation(delay = Exponential(1.0), duration = Inf)
            @test_throws ErrorException Scheduled(iso)
        end
    end

    @testset "A quarantine blocks per contact over its own stretches" begin
        plain = ContactTracing(TraceEveryone(), 1.0, Exponential(1.0), FlagOnly())
        quarantining = ContactTracing(
            TraceEveryone(), 1.0, Exponential(1.0), Quarantine(duration = Dirac(7.0))
        )
        key = EpiBranch.QUARANTINE_STRETCHES_KEY
        contact = Individual(id = 2)

        @test EpiBranch.competing_risk(plain, Individual(id = 1), contact, nothing) ===
            nothing

        # The quarantine blocks over its own record, so a stretch another
        # removal put this host in is not its block to apply: a leaky isolation
        # composed with tracing would otherwise become a perfect one.
        isolated = Individual(id = 3)
        isolated.state[:quarantined] = true
        set_isolated!(isolated, 5.0; release_time = 12.0)
        @test EpiBranch.competing_risk(quarantining, isolated, contact, nothing) ===
            nothing

        # A quarantine with no release blocks from its start for good, which
        # the infectious window closes at as well. `:quarantined` is what
        # `apply_trace!` sets, and what tells the hooks a quarantine reached
        # this contact at all.
        standing = Individual(id = 4)
        standing.state[:quarantined] = true
        EpiBranch.record_removal!(standing, 5.0, Inf; key = key)
        standing_risk = only(
            EpiBranch.competing_risk(quarantining, standing, contact, nothing)
        )
        @test standing_risk.event_time == 5.0
        @test standing_risk.block_probability == 1.0
        @test standing_risk.release_time == Inf
        @test EpiBranch.infectious_removal_time(quarantining, standing) == 5.0

        # One with a release hands the contact back, and a second quarantine
        # later is held alongside the first rather than replacing it.
        lapsing = Individual(id = 5)
        lapsing.state[:quarantined] = true
        for (a, b) in ((5.0, 12.0), (20.0, 27.0))
            EpiBranch.record_removal!(lapsing, a, b; key = key)
        end
        risks = EpiBranch.competing_risk(quarantining, lapsing, contact, nothing)
        @test [(r.event_time, r.release_time) for r in risks] ==
            [(5.0, 12.0), (20.0, 27.0)]
        @test all(r -> r.block_probability == 1.0, risks)
        @test EpiBranch.infectious_removal_time(quarantining, lapsing) == Inf

        # A tracing action that quarantines nobody reads no stretch.
        @test isempty(EpiBranch.removal_gap_host_times(FlagOnly()))
        @test isempty(EpiBranch.removal_gap_host_times(plain))
        @test EpiBranch.removal_gap_host_times(quarantining) == (key,)
    end

    @testset "Scheduled can_lapse" begin
        iso = Isolation(delay = Exponential(1.0), duration = Inf)

        # `Scheduled` reads `can_lapse` from the trigger. `Infections` and
        # `ReportedCases` both count something that can only rise, so neither
        # makes the schedule lapse; a trigger with no opinion is conservative.
        @test !Scheduled(iso; start_after = Infections(10)).can_lapse
        @test !Scheduled(iso; start_after = ReportedCases(10)).can_lapse
        @test Scheduled(iso; start_after = _AlwaysOpenTrigger()).can_lapse

        # What `can_lapse` buys: a schedule that cannot close speaks for the
        # isolation releases its intervention recorded, so a report-gated
        # schedule hands the likelihood the same stretches as the case-gated
        # one it matches. With `can_lapse` these come back empty and the
        # likelihood charges each pair for the time the host was isolated.
        iso7 = Isolation(delay = Exponential(1.0), duration = 7.0)
        by_cases = Scheduled(iso7; start_after_cases = 10)
        by_reports = Scheduled(iso7; start_after = ReportedCases(10))
        @test !isempty(EpiBranch.removal_gap_host_times(by_cases))
        @test EpiBranch.removal_gap_host_times(by_reports) ==
            EpiBranch.removal_gap_host_times(by_cases)
        @test EpiBranch.binding_release(by_reports) == EpiBranch.binding_release(by_cases)
    end
end

@testset "Isolation delay keyword" begin
    iso = Isolation(delay = 2.0, duration = Inf)
    @test iso.delay == 2.0
    @test_throws UndefKeywordError Isolation(duration = Inf)
end

@testset "A wrapper passes admission to the intervention it wraps" begin
    struct _PassThrough{I} <: EpiBranch.InterventionWrapper
        intervention::I
    end
    bp = BranchingProcess(Poisson(4.0), Exponential(3.0))
    late() = Scheduled(
        MassVaccination(leaky_efficacy = 0.5, eligibility_time = 0.0); start_time = 1000.0
    )
    for iv in (late(), _PassThrough(late()), OnRoutes(late(), (:transmission,)))
        st = simulate(
            ModelSpec(bp; interventions = [iv]);
            max_cases = 200, n_initial = 5, rng = StableRNG(3)
        )
        @test count(i -> get(i.state, :vaccinated, false), individuals(st)) == 0
    end
end

@testset "A wrapper passes tracing to the intervention it wraps" begin
    struct _TracePassThrough{I} <: EpiBranch.InterventionWrapper
        intervention::I
    end
    bp = BranchingProcess(Poisson(2.0), Exponential(3.0))
    attrs = clinical_presentation(incubation_period = LogNormal(1.0, 0.5))
    iso = Isolation(delay = Exponential(2.0), duration = Inf)
    ct() = ContactTracing(TraceEveryone(), 1.0, Exponential(0.5), Quarantine(duration = Inf))
    traced(iv) = count(
        i -> get(i.state, :traced, false),
        individuals(
            simulate(
                ModelSpec(bp; attributes = attrs, interventions = [iso, iv]);
                max_cases = 200, n_initial = 5, rng = StableRNG(1)
            )
        )
    )
    n = traced(ct())
    @test n > 0
    @test traced(_TracePassThrough(ct())) == n

    # A wrapper that restricts tracing defines both forms; the race calls the
    # five-argument one.
    struct _TraceGated{I} <: EpiBranch.InterventionWrapper
        intervention::I
    end
    EpiBranch.trace_contacts!(::_TraceGated, state, infector, contacts) = nothing
    EpiBranch.trace_contacts!(::_TraceGated, state, infector, contacts, not_before) = nothing
    @test traced(_TraceGated(ct())) == 0
    @test EpiBranch.trace_contacts!(_TraceGated(ct()), nothing, nothing, nothing) === nothing
    @test EpiBranch.trace_contacts!(_TraceGated(ct()), nothing, nothing, nothing, nothing) === nothing

    # So does one whose methods have typed arguments.
    struct _TraceGatedTyped{I} <: EpiBranch.InterventionWrapper
        intervention::I
    end
    function EpiBranch.trace_contacts!(
            ::_TraceGatedTyped, state::SimulationState, infector::Individual,
            contacts::AbstractVector{<:Individual}
        )
        return nothing
    end
    function EpiBranch.trace_contacts!(
            ::_TraceGatedTyped, state::SimulationState, infector::Individual,
            contacts::AbstractVector{<:Individual}, not_before
        )
        return nothing
    end
    @test traced(_TraceGatedTyped(ct())) == 0

    # The race calls the five-argument form when each contact comes with the
    # time its route opens. There a pass-through wrapper traces the same cases
    # at the same times as the bare intervention, and a blocking wrapper traces
    # none.
    function timed_trace(wrap)
        iv = wrap(
            ContactTracing(
                TraceEveryone(), 1.0, Dirac(0.0), Quarantine(duration = Inf); depth = 3
            )
        )
        state = empty_state(; rng = StableRNG(1))
        EpiBranch.add_individuals!(state, 4, [iv])
        case = individuals(state)[1]
        case.state[:infected] = true
        case.infection_time = 0.0
        set_isolated!(case, 2.0; release_time = Inf)
        neighbours = [filter(j -> 1 <= j <= 4, [i - 1, i + 1]) for i in 1:4]
        contacts = (i, st) -> ((j, j == 3 ? 50.0 : -Inf) for j in neighbours[i])
        EpiBranch._trace_from!(state, case, [iv], contacts, Dict(i => i for i in 1:4))
        return [is_traced(i) ? isolation_time(i) : nothing for i in individuals(state)[2:4]]
    end
    m = timed_trace(identity)
    @test count(!isnothing, m) == 3
    @test m[2] == 50.0
    @test timed_trace(_TracePassThrough) == m
    @test all(isnothing, timed_trace(_TraceGated))
end
