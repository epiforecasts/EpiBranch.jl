using EpiBranch: is_eligible, required_fields, isolation_reference_time

# A case with an onset at 3, a test sampled at 5 and a result that is positive.
function case_with_test(; onset = 3.0, tested = 5.0, positive = true)
    return Individual(
        id = 1, state = Dict{Symbol, Any}(
            :onset_time => onset, :asymptomatic => isnan(onset),
            :test_time => tested, :test_result => positive,
        )
    )
end

@testset "Leaky quarantine" begin
    clinical = clinical_presentation(incubation_period = Dirac(0.5))
    model = BranchingProcess(Dirac(40), Dirac(2.0))

    function second_generation(action)
        ct = ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.0), action)
        state = simulate(
            ModelSpec(model; interventions = [ct], attributes = clinical);
            max_generations = 2, rng = StableRNG(1)
        )
        return count(ind -> ind.generation == 2 && is_infected(ind), individuals(state))
    end

    @testset "construction" begin
        q = Quarantine(duration = 7.0, post_quarantine_transmission = 0.25)
        @test q.post_quarantine_transmission == 0.25
        @test EpiBranch.removal_block_probability(q) == 0.75
        @test EpiBranch.removal_block_probability(Quarantine(duration = 7.0)) == 1.0
        @test EpiBranch.removal_block_probability(Quarantine(7.0)) == 1.0
        @test_throws ArgumentError Quarantine(duration = 7.0, post_quarantine_transmission = 1.5)
        @test_throws ArgumentError Quarantine(duration = 7.0, post_quarantine_transmission = -0.1)
    end

    @testset "a quarantined case transmits the stated fraction" begin
        # Each of the 40 children is quarantined before it transmits, so
        # 1600 grandchildren are proposed and a quarter of them get through.
        @test second_generation(Quarantine(duration = Inf)) == 0
        leaky = second_generation(
            Quarantine(duration = Inf, post_quarantine_transmission = 0.25)
        )
        @test abs(leaky - 400) < 5 * sqrt(1600 * 0.25 * 0.75)
        @test second_generation(
            Quarantine(duration = Inf, post_quarantine_transmission = 1.0)
        ) == 1600
    end

    @testset "a leaky quarantine keeps the window open and blocks per contact" begin
        parent = Individual(id = 1)
        EpiBranch.record_removal!(parent, 2.0, Inf; key = EpiBranch.QUARANTINE_STRETCHES_KEY)
        perfect = ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.0), Quarantine(duration = Inf))
        leaky = ContactTracing(
            OnSymptomOnset(), 1.0, Dirac(0.0),
            Quarantine(duration = Inf, post_quarantine_transmission = 0.25)
        )
        @test EpiBranch.infectious_removal_time(perfect, parent) == 2.0
        @test EpiBranch.infectious_removal_time(leaky, parent) == Inf
        risk = only(EpiBranch.competing_risk(leaky, parent, nothing, nothing))
        @test risk.block_probability == 0.75
        @test only(EpiBranch.competing_risk(perfect, parent, nothing, nothing)).block_probability == 1.0
        @test EpiBranch.removal_gap_host_times(leaky) == (EpiBranch.QUARANTINE_STRETCHES_KEY,)
        @test EpiBranch.removal_block_probability(leaky) == 0.75
        @test EpiBranch.removal_block_probability(
            SourceTracing(
                OnSymptomOnset(), 1.0, Dirac(0.0),
                Quarantine(duration = 7.0, post_quarantine_transmission = 0.5)
            )
        ) == 0.5
    end
end

@testset "Isolation eligibility and trigger combinators" begin
    state = nothing

    @testset "eligibility combines as for tracing" begin
        sympt = case_with_test()
        asympt = case_with_test(onset = NaN)
        both = SymptomaticOnly() & AllCases()
        @test EpiBranch.is_eligible_for_isolation(both, sympt, state)
        @test !EpiBranch.is_eligible_for_isolation(both, asympt, state)
        @test EpiBranch.is_eligible_for_isolation(SymptomaticOnly() | AllCases(), asympt, state)
        @test EpiBranch.is_eligible_for_isolation(!SymptomaticOnly(), asympt, state)
        @test !EpiBranch.is_eligible_for_isolation(!SymptomaticOnly(), sympt, state)
        # A tracing rule is an isolation rule, and the other way round.
        @test EpiBranch.is_eligible_for_isolation(OnSymptomOnset(), sympt, state)
        @test !EpiBranch.is_eligible_for_isolation(OnSymptomOnset(), asympt, state)
        @test is_eligible(SymptomaticOnly(), sympt, nothing, state)
        @test is_eligible(SymptomaticOnly() | AllCases(), asympt, nothing, state)
        @test required_fields(SymptomaticOnly() & OnSymptomOnset()) ==
            [:asymptomatic, :onset_time]
    end

    @testset "triggers take the first or the last time" begin
        c = case_with_test()
        onset = AfterSymptomOnset()
        test = AfterPositiveTest()
        @test isolation_reference_time(onset | test, c, state) == 3.0
        @test isolation_reference_time(onset & test, c, state) == 5.0
        @test isolation_reference_time(onset | test | AfterPositiveTest(name = :pcr), c, state) == 3.0
        # A trigger that never happens does not win a `|` and blocks a `&`.
        negative = case_with_test(positive = false)
        @test isolation_reference_time(onset | test, negative, state) == 3.0
        @test isolation_reference_time(onset & test, negative, state) == Inf
        none = case_with_test(onset = NaN, positive = false)
        @test isolation_reference_time(onset | test, none, state) == Inf
        @test sort(required_fields(onset | test)) ==
            sort([:onset_time, :test_time, :test_result])
    end

    @testset "an Isolation built from them times the isolation" begin
        curve(rng, ind) = t -> 8.0
        assay = Assay(value = load -> 40.0 - 3.0 * load, detect = 2.0)
        function first_case(trigger; prob_asymptomatic = 0.0)
            iso = Isolation(
                delay = 0.5, duration = Inf, trigger = trigger,
                eligibility = SymptomaticOnly() | AllCases()
            )
            st = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(0.0), Exponential(5.0));
                    interventions = [iso],
                    attributes = [
                        clinical_presentation(
                            incubation_period = Dirac(1.5), prob_asymptomatic = prob_asymptomatic
                        ),
                        within_host(curve),
                    ],
                    progression = [Testing(assay = assay, delay = 3.0, from = :infection)]
                );
                max_cases = 1, rng = StableRNG(1)
            )
            return st.individuals[1]
        end
        onset, test = AfterSymptomOnset(), AfterPositiveTest()
        # Onset at 1.5, sample at 3.0, delay 0.5.
        @test isolation_time(first_case(onset | test)) == 2.0
        @test isolation_time(first_case(onset & test)) == 3.5
        # With no onset only the test can isolate, and `&` waits for both.
        @test isolation_time(first_case(onset | test; prob_asymptomatic = 1.0)) == 3.5
        @test !is_isolated(first_case(onset & test; prob_asymptomatic = 1.0))
    end
end
