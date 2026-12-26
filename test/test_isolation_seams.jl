# Custom IsolationEligibility used by the user-extension test below.
struct OnlyOlder <: EpiBranch.IsolationEligibility
    age_threshold::Int
end
function EpiBranch.is_eligible_for_isolation(e::OnlyOlder, ind, state)
    return !is_asymptomatic(ind) && get(ind.state, :age, 0) >= e.age_threshold
end
EpiBranch.required_fields(::OnlyOlder) = [:asymptomatic, :age]

# A ward shut until day 5, blocking with certainty while shut and reopening
# after. Its `Risk` holds plain numbers and looks identical to a standing block,
# which is why `binding_release` has to be declared rather than inferred: this
# one leaves it at the conservative default.
struct ReopeningWard <: EpiBranch.AbstractIntervention end
function EpiBranch.competing_risk(::ReopeningWard, parent, contact, state)
    state.max_infection_time < 5.0 || return nothing
    return Risk(event_time = 0.0, block_probability = 1.0, release_time = Inf)
end
EpiBranch.risk_applies(::ReopeningWard, route) = true

# A removal unrelated to isolation or quarantine, closing the window at a
# fixed time with no `record_removal!` stretch behind it, used below to check
# that a lapsing `Scheduled` leaves such a removal alone.
struct FixedRemoval <: EpiBranch.AbstractIntervention
    time::Float64
end
EpiBranch.infectious_removal_time(f::FixedRemoval, ::Individual) = f.time

@testset "Isolation trait seams" begin
    @testset "Isolation reads only its own removals alongside route-limited quarantine" begin
        iso = Isolation(delay = 0.0, duration = 4.0)
        contact = Individual(id = 2)
        for release in (20.0, Inf)
            parent = Individual(id = 1)
            q = Quarantine(duration = release - 6.0)
            EpiBranch.apply_trace!(q, parent, nothing, 6.0, StableRNG(1))
            ct = ContactTracing(TraceEveryone(), 1.0, Dirac(0.0), q)
            narrowed = OnRoutes(ct, (:community,))
            household = RouteWindow(
                :household; kernel = nothing
            )
            @test EpiBranch.risk_applies(iso, household)
            @test !EpiBranch.risk_applies(narrowed, household)
            @test EpiBranch.competing_risk(iso, parent, contact, nothing) === nothing
            @test EpiBranch.infectious_removal_time(iso, parent) == Inf
            @test isolation_time(parent) == 6.0
            @test is_isolated(parent)

            EpiBranch._isolate!(iso, parent, (rng = StableRNG(1),), 18.0, 4.0)
            risks = EpiBranch.competing_risk(iso, parent, contact, nothing)
            @test [(r.event_time, r.release_time) for r in risks] == [(18.0, 22.0)]
            @test EpiBranch.infectious_removal_time(iso, parent) == Inf
            @test isolation_time(parent) == 6.0
            if isfinite(release)
                model = ModelSpec(BranchingProcess(Poisson(0.0)); interventions = [iso, ct])
                state = EpiBranch.new_state(
                    model.process, EpiBranch.AbstractClinicalTransition[], NoAttributes(), StableRNG(1)
                )
                push!(individuals(state), parent)
                times = EpiBranch.layer_host_times(state, model, ())
                @test times[EpiBranch.REMOVAL_STRETCHES_KEY] == [[(6.0, 22.0)]]
            end
            EpiBranch.reset!(iso, parent)
            @test EpiBranch.competing_risk(iso, parent, contact, nothing) === nothing
            @test isolation_release_time(parent) == release
            permanent = Isolation(delay = 0.0, duration = Inf)
            EpiBranch._isolate!(permanent, parent, (rng = StableRNG(1),), 25.0, Inf)
            @test EpiBranch.infectious_removal_time(permanent, parent) == 25.0
            clear_isolated!(parent)
            @test EpiBranch.infectious_removal_time(permanent, parent) == Inf
            @test !is_isolated(parent)
        end
    end

    @testset "Route-limited quarantine leaves household transmission open with Isolation" begin
        for duration in (14.0, Inf), restrict_routes in (false, true)
            iso = Isolation(delay = 0.0, duration = Inf, test_sensitivity = 0.0)
            q = Quarantine(; duration)
            ct = ContactTracing(TraceEveryone(), 1.0, Dirac(0.0), q)
            interventions = [iso, restrict_routes ? OnRoutes(ct, (:community,)) : ct]
            rng = StableRNG(1)
            state = EpiBranch.new_state(
                BranchingProcess(Dirac(1), Dirac(10.0)),
                sir(30.0),
                clinical_presentation(incubation_period = Dirac(1.0)), rng
            )
            EpiBranch.add_individuals!(state, 3, interventions)
            EpiBranch.apply_trace!(q, individuals(state)[1], state, 6.0, rng)
            edge(to) = (inf, st) -> inf == 1 && !is_infected(individuals(st)[to]) ?
                ((to, Dirac(10.0)),) : ()
            routes = Tuple(
                (
                    RouteWindow(
                        name; kernel = Dirac(10.0),
                        until = (:recovered,)
                    ), edge(to),
                )
                    for (name, to) in ((:community, 2), (:household, 3))
            )
            race!(
                state, [1, 2, 3], rng; routes, interventions
            )
            @test !is_infected(individuals(state)[2])
            @test is_infected(individuals(state)[3]) == restrict_routes
        end
    end

    clinical = clinical_presentation(
        incubation_period = LogNormal(1.5, 0.5),
        prob_asymptomatic = 0.0
    )

    @testset "Default keyword constructor reproduces previous behaviour" begin
        iso = Isolation(delay = Exponential(1.0), duration = Inf)
        @test iso.eligibility isa SymptomaticOnly
        @test iso.test_sensitivity == 1.0
        @test iso.post_isolation_transmission == 0.0
    end

    @testset "AfterSymptomOnset is the default trigger" begin
        iso = Isolation(delay = 1.0, duration = Inf)
        @test iso.trigger isa AfterSymptomOnset
    end

    @testset "AfterPositiveTest isolates a case at its sampling time plus the turnaround" begin
        asymptomatic = clinical_presentation(
            incubation_period = Dirac(1.0), prob_asymptomatic = 1.0
        )
        curve(rng, ind) = t -> 8.0
        assay(detect) = Assay(value = load -> 40.0 - 3.0 * load, detect = detect)
        function first_case(iso; detect = 2.0)
            state = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(0.0), Exponential(5.0));
                    interventions = [iso], attributes = [asymptomatic, within_host(curve)],
                    progression = [Testing(assay = assay(detect), delay = 3.0, from = :infection)]
                );
                max_cases = 1, rng = StableRNG(1)
            )
            return state.individuals[1]
        end
        test_iso = Isolation(
            delay = 0.5, duration = Inf,
            trigger = AfterPositiveTest(), eligibility = AllCases()
        )
        ind = first_case(test_iso)
        @test is_isolated(ind)
        @test isolation_time(ind) == 3.5

        # The default trigger cannot isolate a case without symptoms.
        @test !is_isolated(
            first_case(Isolation(delay = 0.5, duration = Inf, eligibility = AllCases()))
        )

        # A case the test misses is not isolated.
        missed = Isolation(
            delay = 0.5, duration = Inf, test_sensitivity = 0.0,
            trigger = AfterPositiveTest(), eligibility = AllCases()
        )
        @test !is_isolated(first_case(missed))

        # A negative test result does not isolate the case.
        @test !is_isolated(first_case(test_iso; detect = 10.0))
    end

    @testset "AfterPositiveTest follows only the test it names" begin
        asymptomatic = clinical_presentation(
            incubation_period = Dirac(1.0), prob_asymptomatic = 1.0
        )
        curve(rng, ind) = t -> 8.0
        # :pcr samples at day 2 and detects; :serology samples at day 6 and detects.
        progression = [
            Testing(
                assay = Assay(value = load -> 40.0 - 3.0 * load, detect = 2.0),
                delay = 2.0, from = :infection, name = :pcr
            ),
            Testing(
                assay = Assay(value = load -> 40.0 - 3.0 * load, detect = 2.0),
                delay = 6.0, from = :infection, name = :serology
            ),
        ]
        function isolated_at(trigger)
            iso = Isolation(
                delay = 0.5, duration = Inf,
                trigger = trigger, eligibility = AllCases()
            )
            state = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(0.0), Exponential(5.0));
                    interventions = [iso], attributes = [asymptomatic, within_host(curve)],
                    progression = progression
                );
                max_cases = 1, rng = StableRNG(1)
            )
            return isolation_time(state.individuals[1])
        end
        @test isolated_at(AfterPositiveTest(name = :pcr)) == 2.5
        @test isolated_at(AfterPositiveTest(name = :serology)) == 6.5
        # The default name :test matches neither step.
        @test_throws ArgumentError isolated_at(AfterPositiveTest())
        @test EpiBranch.required_fields(AfterPositiveTest(name = :pcr)) ==
            [:pcr_time, :pcr_result]
    end

    @testset "AfterPositiveTest needs no onset" begin
        iso = Isolation(
            delay = 0.5, duration = Inf,
            trigger = AfterPositiveTest(), eligibility = AllCases()
        )
        @test :onset_time ∉ EpiBranch.required_fields(iso)
        @test :onset_time ∈ EpiBranch.required_fields(Isolation(delay = 1.0, duration = Inf))
        spec = ModelSpec(
            BranchingProcess(Poisson(0.0), Exponential(5.0));
            interventions = [iso], attributes = [within_host((rng, ind) -> t -> 8.0)],
            progression = [
                Testing(
                    assay = Assay(value = load -> 40.0 - 3.0 * load, detect = 2.0),
                    delay = 3.0, from = :infection
                ),
            ]
        )
        state = simulate(spec; max_cases = 1, rng = StableRNG(1))
        @test isolation_time(state.individuals[1]) == 3.5
    end

    @testset "A trigger of one's own sets the isolation time" begin
        struct AtInfection <: IsolationTrigger end
        EpiBranch.isolation_reference_time(::AtInfection, ind, state) = ind.infection_time
        iso = Isolation(
            delay = 2.0, duration = Inf,
            trigger = AtInfection(), eligibility = AllCases()
        )
        state = simulate(
            ModelSpec(
                BranchingProcess(Poisson(0.0), Exponential(5.0));
                interventions = [iso],
                attributes = clinical_presentation(incubation_period = Dirac(1.0))
            );
            max_cases = 1, rng = StableRNG(1)
        )
        @test isolation_time(state.individuals[1]) == state.individuals[1].infection_time + 2.0
    end

    @testset "AllCases eligibility tests asymptomatic individuals but does not isolate them" begin
        # Make the population partially asymptomatic, then with AllCases
        # eligibility (and full sensitivity) every case gets
        # :test_positive = true. Isolation is timed from onset, so a case
        # without one is not isolated.
        clin_mixed = clinical_presentation(
            incubation_period = LogNormal(1.5, 0.5), prob_asymptomatic = 0.5
        )
        iso = Isolation(delay = Exponential(1.0), eligibility = AllCases(), duration = Inf)
        rng = StableRNG(42)
        state = simulate(
            ModelSpec(
                BranchingProcess(Poisson(2.0), Exponential(5.0));
                interventions = [iso], attributes = clin_mixed
            );
            max_cases = 100,
            rng = rng
        )
        # AllCases + sensitivity = 1.0 means every individual tests
        # positive, including asymptomatic ones.
        @test all(get(ind.state, :test_positive, false) for ind in individuals(state))
        asymptomatic = filter(is_asymptomatic, individuals(state))
        @test !isempty(asymptomatic)
        @test !any(is_isolated, asymptomatic)
        @test any(is_isolated, filter(!is_asymptomatic, individuals(state)))
    end

    @testset "test_sensitivity accepts a function" begin
        # Age-conditional sensitivity: 0+ → 0%, 50+ → 100%.
        attrs = [clinical, demographics(age_distribution = Uniform(0, 90))]
        iso = Isolation(
            delay = Exponential(0.1),
            test_sensitivity = (rng, ind) -> ind.state[:age] >= 50 ? 1.0 : 0.0, duration = Inf
        )
        rng = StableRNG(13)
        state = simulate(
            ModelSpec(
                BranchingProcess(Poisson(2.0), Exponential(5.0));
                interventions = [iso], attributes = attrs
            );
            max_cases = 100,
            rng = rng
        )
        for ind in individuals(state)
            expected = !is_asymptomatic(ind) && ind.state[:age] >= 50
            @test get(ind.state, :test_positive, false) == expected
        end
    end

    @testset "delay accepts a function" begin
        # Age-conditional delay stands in for a delay that depends on
        # per-individual state recorded by another intervention, e.g. a
        # group's own event time.
        attrs = [clinical, demographics(age_distribution = Uniform(0, 90))]
        iso = Isolation(
            delay = (rng, ind) -> ind.state[:age] >= 50 ? 0.1 : 5.0, duration = Inf
        )
        rng = StableRNG(21)
        state = simulate(
            ModelSpec(
                BranchingProcess(Poisson(2.0), Exponential(5.0));
                interventions = [iso], attributes = attrs
            );
            max_cases = 100,
            rng = rng
        )
        # Isolation time is only set once `resolve_individual!` has run on an
        # individual, which does not happen for every case before the run
        # stops at `max_cases`; restrict the check to those it did reach.
        checked = 0
        for ind in individuals(state)
            is_test_positive(ind) || continue
            isfinite(isolation_time(ind)) || continue
            checked += 1
            expected_delay = ind.state[:age] >= 50 ? 0.1 : 5.0
            @test isolation_time(ind) - onset_time(ind) ≈ expected_delay
        end
        @test checked > 0
    end

    @testset "required_fields dispatches on eligibility" begin
        # Default SymptomaticOnly requires :asymptomatic.
        @test :asymptomatic in EpiBranch.required_fields(
            Isolation(delay = Exponential(1.0), duration = Inf)
        )
        # AllCases doesn't.
        @test :asymptomatic ∉ EpiBranch.required_fields(
            Isolation(delay = Exponential(1.0), eligibility = AllCases(), duration = Inf)
        )
        # Custom eligibility declares its own required fields.
        @test :age in EpiBranch.required_fields(
            Isolation(delay = Exponential(1.0), eligibility = OnlyOlder(50), duration = Inf)
        )
    end

    @testset "Custom IsolationEligibility integrates end-to-end" begin
        attrs = [clinical, demographics(age_distribution = Uniform(0, 90))]
        iso = Isolation(delay = Exponential(0.1), eligibility = OnlyOlder(50), duration = Inf)
        rng = StableRNG(17)
        state = simulate(
            ModelSpec(
                BranchingProcess(Poisson(2.0), Exponential(5.0));
                interventions = [iso], attributes = attrs
            );
            max_cases = 100,
            rng = rng
        )
        for ind in individuals(state)
            ind.state[:test_positive] && @test ind.state[:age] >= 50
        end
    end

    @testset "A certain block past a bounded kernel's reach ends the pair" begin
        # The window now runs to recovery, so a blocked proposal asks the kernel
        # for a later contact. Under a kernel whose support ends inside the
        # window the remaining integrated hazard is infinite, which the race
        # refuses to sample against. A block certain to cover the rest of that
        # support answers every contact that could still happen, so the pair
        # ends; one that lapses inside it leaves contacts it does not block, and
        # the redraws terminate on one of them. Before the fix both threw.
        prog = sir(30.0)
        attrs = clinical_presentation(incubation_period = Dirac(3.0))
        kernel = Uniform(0.0, 10.0)
        function race(duration)
            iso = Isolation(delay = Dirac(1.0), duration = duration)
            rng = StableRNG(3)
            state = EpiBranch.new_state(
                BranchingProcess(Dirac(1), kernel), prog, attrs, rng
            )
            EpiBranch.add_individuals!(state, 2, [iso])
            race!(
                state, [1, 2], rng; from = :infection, until = (:recovered,),
                interventions = [iso],
                targets = (inf, st) -> inf == 1 && !is_infected(individuals(st)[2]) ?
                    ((2, kernel),) : ()
            )
            return state
        end

        # Isolated on day 4, released on day 11, past the kernel's support: no
        # contact after day 4 can transmit, so the pair ends rather than erroring.
        covered = race(Dirac(7.0))
        @test isolation_release_time(individuals(covered)[1]) == 11.0
        @test !is_infected(individuals(covered)[2])

        # Released on day 7 instead, inside the support: the same seed infects
        # the contact after the release.
        lapses = race(Dirac(3.0))
        @test isolation_release_time(individuals(lapses)[1]) == 7.0
        @test is_infected(individuals(lapses)[2])
        @test individuals(lapses)[2].infection_time > 7.0
    end

    @testset "Only a binding release can end a pair, and wrappers forward it" begin
        # The race reads a release only from a component that says its releases
        # bind. A recorded stretch is append-only, so the removals declare it,
        # and a schedule that can close declares it away again. Without the
        # declaration a certain block raises rather than silently dropping
        # contacts that could still transmit.
        iso = Isolation(delay = Dirac(1.0), duration = Dirac(7.0))
        @test EpiBranch.binding_release(iso)
        @test EpiBranch.binding_release(Scheduled(iso; start_time = 0.0))
        @test EpiBranch.binding_release(Scheduled(iso; start_after_cases = 2))
        @test EpiBranch.binding_release(CapacityConstrained(iso; budget_per_period = 1.0e6))
        @test !EpiBranch.binding_release(Scheduled(iso; start_time = 0.0, end_time = 10.0))
        @test !EpiBranch.binding_release(ReopeningWard())

        prog = sir(30.0)
        attrs = clinical_presentation(incubation_period = Dirac(3.0))
        kernel = Uniform(0.0, 10.0)
        function race(interventions)
            rng = StableRNG(3)
            state = EpiBranch.new_state(
                BranchingProcess(Dirac(1), kernel), prog, attrs, rng
            )
            EpiBranch.add_individuals!(state, 2, interventions)
            race!(
                state, [1, 2], rng; from = :infection, until = (:recovered,),
                interventions = interventions,
                targets = (inf, st) -> inf == 1 && !is_infected(individuals(st)[2]) ?
                    ((2, kernel),) : ()
            )
            return state
        end

        # A start-only schedule keeps the window open and relies on the
        # per-contact block, so its release has to reach the race: before the
        # fix this threw, the gate having read whether the wrapper could lapse
        # rather than whether its releases bind.
        wrapped = race([Scheduled(iso; start_time = 0.0)])
        @test isolation_release_time(individuals(wrapped)[1]) == 11.0
        @test !is_infected(individuals(wrapped)[2])

        # The ward's block looks certain at this proposal and lifts at day 5, so
        # ending the pair would lose the contacts after it. The race says so
        # instead of guessing.
        @test_throws ArgumentError race([ReopeningWard()])
    end

    @testset "A leaky isolation records its own stretch and keeps its window open" begin
        # Leaky isolation reduces each contact's hazard and removes nobody, so
        # it has no window to close. A reader of the recorded stretch, such as
        # the likelihood or `household_offspring`, needs it apart from a
        # complete removal's, so the two are never merged together and
        # `removal_block_probability` says how much of it to weight as
        # blocked. A wrapper that cannot read stretches must not narrow the
        # window for it either, which would turn the reduction into a
        # permanent, perfect removal.
        leaky = Isolation(
            delay = Dirac(1.0), duration = Dirac(7.0),
            post_isolation_transmission = 0.5
        )
        perfect = Isolation(delay = Dirac(1.0), duration = Dirac(7.0))
        permanent = Isolation(delay = Dirac(1.0), duration = Inf)
        case = Individual(id = 1)
        set_isolated!(case, 8.0; release_time = 15.0)

        @test EpiBranch.removal_gap_host_times(leaky) ==
            (EpiBranch.LEAKY_REMOVAL_STRETCHES_KEY,)
        @test EpiBranch.removal_block_probability(leaky) == 0.5
        @test EpiBranch.removal_gap_host_times(perfect) ==
            (EpiBranch.ISOLATION_STRETCHES_KEY,)
        @test EpiBranch.removal_block_probability(perfect) == 1.0
        for wrap in (
                identity,
                iv -> Scheduled(iv; start_time = 0.0),
                iv -> Scheduled(iv; start_time = 0.0, end_time = 10.0),
                iv -> CapacityConstrained(iv; budget_per_period = 1.0e6),
            )
            @test EpiBranch.infectious_removal_time(wrap(leaky), case) == Inf
        end

        # The same lapsing wrapper leaves a perfect isolation's window open: the
        # recorded stretch has its own release, which the per-contact risk
        # re-checks the schedule against at every proposal regardless.
        # Narrowing here would turn a removal due to lapse into one that
        # never does.
        lapsing = Scheduled(perfect; start_time = 0.0, end_time = 10.0)
        @test EpiBranch.infectious_removal_time(lapsing, case) == Inf

        # A removal with no release of its own still has the schedule to hand
        # the case back: the window stays open so the schedule's own end, not
        # the isolation's start, decides when transmission resumes.
        permanent_case = Individual(id = 2)
        set_isolated!(permanent_case, 8.0; release_time = Inf, key = EpiBranch.ISOLATION_STRETCHES_KEY)
        lapsing_permanent = Scheduled(permanent; start_time = 0.0, end_time = 10.0)
        @test EpiBranch.infectious_removal_time(lapsing_permanent, permanent_case) == Inf

        # A host no removal reached has no permanent removal to narrow to.
        @test EpiBranch.permanent_removal_time(Individual(id = 3)) == Inf

        # The loop runs behind a function barrier. Reading a recorded stretch
        # allocates at most the boxed result.
        EpiBranch.permanent_removal_time(permanent_case, EpiBranch.ISOLATION_STRETCHES_KEY)
        @test (
            @allocated EpiBranch.permanent_removal_time(
                permanent_case, EpiBranch.ISOLATION_STRETCHES_KEY
            )
        ) <= 32
        @test EpiBranch.permanent_removal_time(permanent_case, EpiBranch.ISOLATION_STRETCHES_KEY) == 8.0
        @test EpiBranch.infectious_removal_time(lapsing, Individual(id = 4)) == Inf

        # A removal that does not go through `record_removal!`, such as a
        # custom mortality intervention, has no releasable stretch for a
        # lapsing schedule to hand back: its own closing time stands even
        # when wrapped.
        fixed = Scheduled(FixedRemoval(20.0); start_time = 0.0, end_time = 100.0)
        @test EpiBranch.infectious_removal_time(fixed, Individual(id = 5)) == 20.0
    end

    @testset "A lapsed isolation lets the case go again, on every engine" begin
        # Isolated on day 4 for 7 days (released day 11), recovering on day 30,
        # meeting its one contact at a fixed interval of 15 days — after the
        # release, so the contact should go through on every engine. Before the
        # fix, a continuous-time window closed for good at the isolation time,
        # missing this contact entirely.
        prog = sir(30.0)
        attrs = clinical_presentation(incubation_period = Dirac(3.0))
        iso = Isolation(delay = Dirac(1.0), duration = Dirac(7.0))

        # The continuous-time race, which `HouseholdProcess` and `NetworkProcess`
        # share.
        rng = StableRNG(1)
        state = EpiBranch.new_state(
            BranchingProcess(Dirac(1), Dirac(15.0)), prog, attrs, rng
        )
        EpiBranch.add_individuals!(state, 2, [iso])
        race!(
            state, [1, 2], rng; from = :infection, until = (:recovered,),
            interventions = [iso],
            targets = (inf, st) -> inf == 1 && !is_infected(individuals(st)[2]) ?
                ((2, Dirac(15.0)),) : ()
        )
        @test isolation_time(individuals(state)[1]) == 4.0
        @test isolation_release_time(individuals(state)[1]) == 11.0
        @test is_infected(individuals(state)[2])

        # The other half of the same seam: a contact due inside [4, 11) is
        # blocked, which is what the per-contact risk has to do now that the
        # window no longer closes at the isolation. Without it the release
        # would hand the case back and block nobody at all.
        inside_rng = StableRNG(1)
        inside = EpiBranch.new_state(
            BranchingProcess(Dirac(1), Dirac(7.0)), prog, attrs, inside_rng
        )
        EpiBranch.add_individuals!(inside, 2, [iso])
        race!(
            inside, [1, 2], inside_rng; from = :infection, until = (:recovered,),
            interventions = [iso],
            targets = (inf, st) -> inf == 1 && !is_infected(individuals(st)[2]) ?
                ((2, Dirac(7.0)),) : ()
        )
        @test isolation_time(individuals(inside)[1]) == 4.0
        @test isolation_release_time(individuals(inside)[1]) == 11.0
        @test !is_infected(individuals(inside)[2])

        # The same isolation and fixed contact time through `simulate`.
        gen_state = simulate(
            ModelSpec(
                BranchingProcess(Dirac(1), Dirac(15.0));
                progression = prog, attributes = attrs, interventions = [iso]
            );
            max_cases = 2, rng = StableRNG(1)
        )
        secondary = [ind for ind in individuals(gen_state) if ind.parent_id != 0]
        @test length(secondary) == 1
        @test is_infected(only(secondary))
    end

    @testset "A scheduled isolation with no duration still ends with the schedule" begin
        # Isolated on day 4 with no `duration` of its own, under a schedule
        # that ends on day 10. A contact at day 7 falls inside the schedule's
        # window and is blocked; one at day 15 falls after the schedule ends
        # and should go through, exactly as it would with a finite duration
        # that happened to release the case before day 15. Before the fix,
        # the continuous-time window closed for good at the isolation's own
        # start, missing both the release and the later contact.
        prog = sir(30.0)
        attrs = clinical_presentation(incubation_period = Dirac(3.0))
        iso = Scheduled(
            Isolation(delay = Dirac(1.0), duration = Inf);
            start_time = 0.0, end_time = 10.0
        )

        rng = StableRNG(1)
        state = EpiBranch.new_state(
            BranchingProcess(Dirac(1), Dirac(15.0)), prog, attrs, rng
        )
        EpiBranch.add_individuals!(state, 2, [iso])
        race!(
            state, [1, 2], rng; from = :infection, until = (:recovered,),
            interventions = [iso],
            targets = (inf, st) -> inf == 1 && !is_infected(individuals(st)[2]) ?
                ((2, Dirac(15.0)),) : ()
        )
        @test isolation_time(individuals(state)[1]) == 4.0
        @test isolation_release_time(individuals(state)[1]) == Inf
        @test is_infected(individuals(state)[2])

        inside_rng = StableRNG(1)
        inside = EpiBranch.new_state(
            BranchingProcess(Dirac(1), Dirac(7.0)), prog, attrs, inside_rng
        )
        EpiBranch.add_individuals!(inside, 2, [iso])
        race!(
            inside, [1, 2], inside_rng; from = :infection, until = (:recovered,),
            interventions = [iso],
            targets = (inf, st) -> inf == 1 && !is_infected(individuals(st)[2]) ?
                ((2, Dirac(7.0)),) : ()
        )
        @test isolation_time(individuals(inside)[1]) == 4.0
        @test !is_infected(individuals(inside)[2])
    end

    @testset "A schedule that never lapses still hands the case back" begin
        # Wrapping the same isolation in a schedule whose `end_time` is never
        # reached, or a predicate that never turns false, must not change the
        # answer. The per-contact risk re-checks the schedule at every
        # proposal regardless, and the release still hands the case back.
        # Before the fix, a wrapper that could lapse closed the window at the
        # isolation's own start whatever its own condition actually did,
        # missing this contact entirely.
        prog = sir(30.0)
        attrs = clinical_presentation(incubation_period = Dirac(3.0))
        iso = Isolation(delay = Dirac(1.0), duration = Dirac(7.0))

        for wrapped in (
                Scheduled(iso; start_time = 0.0, end_time = 1.0e6),
                Scheduled(iso, state -> true),
            )
            rng = StableRNG(1)
            state = EpiBranch.new_state(
                BranchingProcess(Dirac(1), Dirac(15.0)), prog, attrs, rng
            )
            EpiBranch.add_individuals!(state, 2, [wrapped])
            race!(
                state, [1, 2], rng; from = :infection, until = (:recovered,),
                interventions = [wrapped],
                targets = (inf, st) -> inf == 1 && !is_infected(individuals(st)[2]) ?
                    ((2, Dirac(15.0)),) : ()
            )
            @test isolation_release_time(individuals(state)[1]) == 11.0
            @test is_infected(individuals(state)[2])
        end
    end
end

@testset "Isolation's closed form accounts for vaccine symptom_efficacy" begin
    off, gt = NegBin(2.0, 0.5), Gamma(2.0, 2.5)
    cp = clinical_presentation(incubation_period = Gamma(2.0, 2.0), prob_asymptomatic = 0.3)
    iso = Isolation(delay = 1.0, duration = Inf)
    function spec_with(se)
        mv = MassVaccination(
            leaky_efficacy = 0.5, eligibility_time = 0.0, coverage = 0.6, disease_efficacy = (symptomatic = se,)
        )
        return ModelSpec(BranchingProcess(off, gt); interventions = [mv, iso], attributes = cp)
    end
    R0 = reproduction_number(spec_with(0.0))
    R9 = reproduction_number(spec_with(0.9))
    @test R9 > R0
    # Simulated value from the same model: about 1.12.
    @test isapprox(R9, 1.12; atol = 0.05)
end

struct _OnsetBlockingVaccine <: AbstractVaccination
    effect::VaccineEffect
end
EpiBranch.vaccine_effect(v::_OnsetBlockingVaccine) = v.effect
# A closed form of its own for the offspring law, silent about onset.
EpiBranch.analytic_offspring_effect(::_OnsetBlockingVaccine, offspring, spec) = offspring

struct _DeclaredOnsetVaccine <: AbstractVaccination
    effect::VaccineEffect
end
EpiBranch.vaccine_effect(v::_DeclaredOnsetVaccine) = v.effect
EpiBranch.analytic_offspring_effect(::_DeclaredOnsetVaccine, offspring, spec) = offspring
EpiBranch.analytic_asymptomatic_share(::_DeclaredOnsetVaccine) = 0.4

@testset "Isolation's closed form refuses a vaccine it cannot read" begin
    off, gt = NegBin(2.0, 0.5), Gamma(2.0, 2.5)
    cp = clinical_presentation(incubation_period = Gamma(2.0, 2.0), prob_asymptomatic = 0.3)
    iso = Isolation(delay = 1.0, duration = Inf)
    mv = MassVaccination(
        leaky_efficacy = 0.5, eligibility_time = 0.0, coverage = 0.6, disease_efficacy = (symptomatic = 0.9,)
    )
    custom = _OnsetBlockingVaccine(VaccineEffect(leaky_efficacy = 0.5, disease_efficacy = (symptomatic = 0.9,)))
    spec(ivs) = ModelSpec(BranchingProcess(off, gt); interventions = ivs, attributes = cp)
    @test_throws ArgumentError reproduction_number(spec([custom, iso]))
    @test_throws ArgumentError reproduction_number(
        spec([Scheduled(mv; start_time = 5.0), iso])
    )
    @test isfinite(reproduction_number(spec([mv, iso])))
    # A check for a closed form reads the same refusal as "no" and falls back to simulation.
    @test !EpiBranch._has_closed_form_law(spec([custom, iso]))
    @test !EpiBranch._has_closed_form_law(spec([Scheduled(mv; start_time = 5.0), iso]))
    # A vaccine that declares its share is accepted; inside a wrapper it is refused.
    declared = _DeclaredOnsetVaccine(VaccineEffect(leaky_efficacy = 0.5, disease_efficacy = (symptomatic = 0.9,)))
    # The declared 0.4 adds to the baseline asymptomatic share of 0.3.
    cp_equiv = clinical_presentation(
        incubation_period = Gamma(2.0, 2.0), prob_asymptomatic = 0.3 + 0.7 * 0.4
    )
    plain = ModelSpec(BranchingProcess(off, gt); interventions = [iso], attributes = cp_equiv)
    @test reproduction_number(spec([declared, iso])) ≈ reproduction_number(plain)
    @test_throws ArgumentError reproduction_number(
        spec([Scheduled(declared; start_time = 5.0), iso])
    )
end

@testset "A Testing sensitivity is checked inside a wrapper" begin
    test = Testing(
        assay = Assay(value = load -> 40.0 - 3.3 * load, detect = 2.0), delay = Gamma(2.0, 1.0)
    )
    iso = Isolation(delay = 1.0, test_sensitivity = test, duration = Inf)
    @test_throws ArgumentError ModelSpec(
        BranchingProcess(NegBin(2.0, 0.5), Gamma(2.0, 2.5));
        interventions = [Scheduled(iso; start_time = 5.0)]
    )
end

@testset "Isolation's closed form blocks [T, T + D) at point masses" begin
    off = NegBin(2.5, 0.5)
    cp = clinical_presentation(incubation_period = 2.0)
    mk(g, iso) = ModelSpec(BranchingProcess(off, g); attributes = cp, interventions = [iso])
    # Isolation at T = 3: a transmission due exactly then is blocked.
    iso = Isolation(delay = 1.0, duration = Inf)
    @test reproduction_number(mk(Dirac(3.0), iso)) ≈ 0.0 atol = 1.0e-12
    @test reproduction_number(mk(Dirac(2.0), iso)) ≈ 2.5
    g = DiscreteNonParametric(1:4, [0.1, 0.4, 0.3, 0.2])
    @test reproduction_number(mk(g, iso)) ≈ 2.5 * 0.5
    @test extinction_probability(mk(g, iso)) ≈ extinction_probability(NegBin(1.25, 0.5))
    sim = simulate(mk(g, iso), 4000; max_cases = 300, rng = StableRNG(2))
    @test containment_probability(sim).proportion ≈ extinction_probability(mk(g, iso)) atol = 0.03
    # Release at T + D = 5: a transmission due exactly then happens.
    rel = Isolation(delay = 1.0, duration = 2.0)
    @test reproduction_number(mk(Dirac(5.0), rel)) ≈ 2.5
    @test reproduction_number(mk(Dirac(4.0), rel)) ≈ 0.0 atol = 1.0e-12
    g2 = DiscreteNonParametric(3:6, [0.1, 0.4, 0.3, 0.2])
    @test reproduction_number(mk(g2, rel)) ≈ 2.5 * 0.5
    sim2 = simulate(mk(g2, rel), 4000; max_cases = 300, rng = StableRNG(3))
    @test containment_probability(sim2).proportion ≈ extinction_probability(mk(g2, rel)) atol = 0.03
    # A mixture with an atom at the isolation time takes the left limit of each component.
    mix = MixtureModel([Dirac(3.0), Poisson(2.0)], [0.4, 0.6])
    left = 0.4 * 0.0 + 0.6 * cdf(Poisson(2.0), 2)
    @test reproduction_number(mk(mix, iso)) ≈ 2.5 * left
    # A censored generation time has an atom at its upper bound.
    cens = censored(Gamma(2.0, 1.0), upper = 3.0)
    @test EpiBranch._cdf_left(cens, 3.0) ≈ cdf(Gamma(2.0, 1.0), 3.0)
    @test EpiBranch._cdf_left(cens, 3.0) < cdf(cens, 3.0)
    @test EpiBranch._cdf_left(cens, 3.5) ≈ 1.0
    @test reproduction_number(mk(cens, iso)) ≈ 2.5 * cdf(Gamma(2.0, 1.0), 3.0)
    @test_throws ArgumentError EpiBranch._cdf_left("not a distribution", 3.0)
end

@testset "post_isolation_transmission takes a number, a distribution or a function" begin
    model = BranchingProcess(NegBin(3.0, 0.5), LogNormal(1.6, 0.5))
    attrs = clinical_presentation(incubation_period = LogNormal(1.5, 0.5))
    run(iso) = simulate(
        ModelSpec(model; interventions = [iso], attributes = attrs);
        n_initial = 30, max_cases = 300, rng = StableRNG(7)
    )
    sizes(state) = [length(state.individuals), count(is_isolated, state.individuals)]

    # A point mass gives the same results as the number it holds.
    number = Isolation(delay = 1.0, duration = Inf, post_isolation_transmission = 0.5)
    point = Isolation(delay = 1.0, duration = Inf, post_isolation_transmission = Dirac(0.5))
    func = Isolation(delay = 1.0, duration = Inf, post_isolation_transmission = (rng, ind) -> 0.5)
    @test sizes(run(number))[1] > 100
    @test sizes(run(point)) == sizes(run(number))
    @test sizes(run(func)) == sizes(run(number))

    # A distribution is drawn once per case and stays between 0 and 1.
    beta = Isolation(delay = 1.0, duration = Inf, post_isolation_transmission = Beta(2, 8))
    state = run(beta)
    draws = [i.state[:_post_isolation_transmission] for i in state.individuals if haskey(i.state, :_post_isolation_transmission)]
    @test length(draws) == length(state.individuals)
    @test all(0 .<= draws .<= 1)
    @test length(unique(draws)) > 1

    # A draw outside [0, 1] is an error.
    bad = Isolation(delay = 1.0, duration = Inf, post_isolation_transmission = Normal(3, 0.1))
    @test_throws ArgumentError run(bad)

    # A likelihood needs a number.
    @test_throws ArgumentError EpiBranch.removal_block_probability(beta)
end

# An isolation trigger written outside the package that reads a test result.
struct _AnyPositiveTest <: EpiBranch.IsolationTrigger end
function EpiBranch.isolation_reference_time(::_AnyPositiveTest, individual, state)
    return get(individual.state, :test_result, false)::Bool ?
        get(individual.state, :test_time, Inf) : Inf
end
EpiBranch.required_transitions(::_AnyPositiveTest) = (Testing,)

@testset "Isolation triggers declare the transitions they need" begin
    @test EpiBranch.required_transitions(AfterSymptomOnset()) == ()
    @test EpiBranch.required_transitions(AfterPositiveTest()) == (Testing => :test,)
    @test EpiBranch.required_transitions(AfterSymptomOnset() & AfterPositiveTest()) == (Testing => :test,)
    # Either part of `|` can isolate alone, so only a shared need is a need.
    @test EpiBranch.required_transitions(AfterSymptomOnset() | AfterPositiveTest()) == ()
    @test EpiBranch.required_transitions(
        AfterPositiveTest() | (AfterSymptomOnset() & AfterPositiveTest())
    ) == (Testing => :test,)
    @test EpiBranch.required_transitions(AfterSymptomOnset() & AfterSymptomOnset()) == ()
    @test EpiBranch.required_transitions(_AnyPositiveTest() & AfterPositiveTest(name = :pcr)) ==
        (Testing, Testing => :pcr)

    iso(trigger) = Isolation(delay = 1.0, duration = Inf, trigger = trigger)
    sensitive = Isolation(
        delay = 1.0, duration = Inf,
        test_sensitivity = Testing(assay = Assay(value = load -> 40.0, detect = 2.0), delay = 1.0)
    )
    @test EpiBranch.required_transitions(iso(AfterSymptomOnset())) == ()
    @test EpiBranch.required_transitions(iso(_AnyPositiveTest())) == (Testing,)
    @test EpiBranch.required_transitions(sensitive) == (Testing,)

    model = BranchingProcess(NegBin(2.0, 0.5), Gamma(2.0, 2.5))
    testing = Testing(assay = Assay(value = load -> 40.0, detect = 2.0), delay = 1.0)
    @test_throws ArgumentError ModelSpec(model; interventions = [iso(_AnyPositiveTest())])
    @test_throws ArgumentError ModelSpec(
        model; interventions = [Scheduled(iso(_AnyPositiveTest() & AfterSymptomOnset()); start_time = 5.0)]
    )
    @test ModelSpec(
        model; interventions = [iso(AfterSymptomOnset() | AfterPositiveTest())]
    ) isa ModelSpec
    @test ModelSpec(model; interventions = [iso(_AnyPositiveTest())], progression = [testing]) isa ModelSpec
    @test ModelSpec(model; interventions = [iso(AfterSymptomOnset())]) isa ModelSpec
end

struct _OnsetFreeVaccine <: EpiBranch.AbstractIntervention end
EpiBranch.removes_onsets(::_OnsetFreeVaccine) = true

@testset "The closed form of Isolation refuses an intervention that removes onsets" begin
    @test !EpiBranch.removes_onsets(Isolation(delay = 0.0, duration = Inf))
    @test_throws ArgumentError EpiBranch.analytic_asymptomatic_share(_OnsetFreeVaccine())
    @test_throws ArgumentError EpiBranch.analytic_asymptomatic_share(
        Scheduled(_OnsetFreeVaccine(); start_time = 5.0)
    )
    @test EpiBranch.analytic_asymptomatic_share(Isolation(delay = 0.0, duration = Inf)) == 0.0
end
