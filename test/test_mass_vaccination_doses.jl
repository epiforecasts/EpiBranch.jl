using Distributions
using StableRNGs
using Statistics

# A rule that protects every dose it gives, to show a dosing rule needs only
# `protected_by_doses`.
struct _NeverWastes <: AbstractDosing end
function EpiBranch.protected_by_doses(::_NeverWastes, rng, doses, protection, susceptibles, vaccinated, size)
    return min(doses, susceptibles)
end

# A wrapper that keeps the wrapped intervention under another name.
struct _InnerWrapper{I <: AbstractIntervention} <: EpiBranch.InterventionWrapper
    inner::I
end
EpiBranch.wrapped_intervention(w::_InnerWrapper) = w.inner
EpiBranch.trace_contacts!(w::_InnerWrapper, args...) =
    EpiBranch.trace_contacts!(EpiBranch.wrapped_intervention(w), args...)

@testset "MassVaccination with a dose budget" begin
    mass(; kwargs...) = MassVaccination(; leaky_efficacy = 0.9, eligibility_time = 0.0, kwargs...)
    budget(iv, doses; kwargs...) = CapacityConstrained(iv; budget_per_period = doses, kwargs...)

    @testset "the dosing rule is a field, random by default" begin
        @test mass().dosing isa RandomDosing
        @test mass(dosing = _NeverWastes()).dosing isa _NeverWastes
        @test occursin("dosing = ", sprint(show, mass()))
    end

    @testset "random dosing protects as many as the doses reach" begin
        protected(doses, e, s, n; seed = 1) = EpiBranch.protected_by_doses(
            RandomDosing(), StableRNG(seed), doses, e, s, 0, n
        )
        @test protected(0, 0.9, 500, 1000) == 0
        @test protected(100, 0.0, 500, 1000) == 0
        @test protected(100, 0.9, 0, 1000) == 0
        # Doses beyond the susceptibles cannot protect more than there are.
        @test protected(10^6, 1.0, 500, 1000) == 500
        # Each dose reaches a susceptible with probability s / n and protects it
        # with probability `leaky_efficacy`, so s susceptibles fall to s exp(-e d / n).
        reps = 400
        draws = [protected(2_000, 0.8, 800, 1_000; seed = i) for i in 1:reps]
        expected = 800 * (1 - exp(-0.8 * 2_000 / 1_000))
        @test abs(mean(draws) - expected) < 4 * std(draws) / sqrt(reps)
    end

    @testset "dosing rules that follow the susceptibles or favour the vaccinated" begin
        protected(rule, doses, e, s, v, n; seed = 1) = EpiBranch.protected_by_doses(
            rule, StableRNG(seed), doses, e, s, v, n
        )
        reps = 400
        mean_of(rule, args...) = mean(protected(rule, args...; seed = i) for i in 1:reps)
        # Doses go to susceptibles only: each of s susceptibles escapes d doses
        # with probability (1 - e / s)^d.
        s, d, e = 400, 600, 0.8
        expected = s * (1 - (1 - e / s)^d)
        draws = [protected(SusceptibleDosing(), d, e, s, 0, 1_000; seed = i) for i in 1:reps]
        @test abs(mean(draws) - expected) < 4 * std(draws) / sqrt(reps)
        @test protected(SusceptibleDosing(), 10^6, 1.0, 500, 0, 1_000) == 500
        # A weight of 1 is random dosing, whatever the vaccinated count.
        same = [
            protected(FavourVaccinated(1.0), 2_000, 0.8, 800, 100, 1_000; seed = i)
                for i in 1:reps
        ]
        random = [
            protected(RandomDosing(), 2_000, 0.8, 800, 100, 1_000; seed = i)
                for i in 1:reps
        ]
        @test same == random
        # A weight above 1 leaves fewer doses for the unprotected. The pool is
        # the unprotected plus the weighted protected.
        draws = [
            protected(FavourVaccinated(3.0), 2_000, 0.8, 600, 300, 1_000; seed = i)
                for i in 1:reps
        ]
        expected = 600 * (1 - (1 - 0.8 / (700 + 3 * 300))^2_000)
        @test abs(mean(draws) - expected) < 4 * std(draws) / sqrt(reps)
        @test protected(FavourVaccinated(3.0), 2_000, 0.8, 600, 300, 1_000) <
            protected(FavourVaccinated(1.0), 2_000, 0.8, 600, 300, 1_000)
        @test_throws ArgumentError FavourVaccinated(-1.0)
    end

    @testset "the protected accumulate in the counts and feed the next batch" begin
        susceptibles = [1_000]
        protected = [0]
        c = EpiBranch._campaign(
            budget(mass(dosing = FavourVaccinated(0.0)), 5_000.0), (0.0, Inf), nothing
        )
        EpiBranch._vaccinate!(StableRNG(1), c, 0.0, 1.0, susceptibles, [1_000], protected)
        @test protected[1] > 0
        @test susceptibles[1] == 1_000 - protected[1]
    end

    @testset "a budget per type doses one type only" begin
        campaign = budget(mass(), PerGroup(2 => 40_000.0, 1 => 0.0))
        pop = Population([50_000, 50_000])
        c = EpiBranch._by_type(EpiBranch._campaign(campaign, (0.0, Inf), nothing), pop)
        susceptibles = [50_000, 50_000]
        EpiBranch._vaccinate!(StableRNG(1), c, 0.0, 1.0, susceptibles, [50_000, 50_000], [0, 0])
        @test susceptibles[1] == 50_000
        @test susceptibles[2] < 50_000 - 10_000
    end

    @testset "a shared budget is spread over the types by size" begin
        campaign = budget(mass(dosing = _NeverWastes()), 10_000.0)
        c = EpiBranch._campaign(campaign, (0.0, Inf), nothing)
        reps = 100
        firsts = map(1:reps) do i
            susceptibles = [20_000, 80_000]
            EpiBranch._vaccinate!(StableRNG(i), c, 0.0, 1.0, susceptibles, [20_000, 80_000], [0, 0])
            20_000 - susceptibles[1]
        end
        # A fifth of the doses go to the first type.
        @test abs(mean(firsts) - 2_000) < 4 * std(firsts) / sqrt(reps)
    end

    @testset "a budget is spent on those who accept, not on refusals" begin
        c = EpiBranch._campaign(budget(mass(coverage = 0.5, dosing = _NeverWastes()), 400.0), (0.0, Inf), nothing)
        susceptibles = [1_000]
        EpiBranch._vaccinate!(StableRNG(1), c, 0.0, 1.0, susceptibles, [1_000], [0])
        # Half of the 1000 accept, which exceeds the 400 doses.
        @test susceptibles[1] == 600
    end

    @testset "a group of one is vaccinated with probability equal to the coverage" begin
        c = EpiBranch._campaign(budget(mass(coverage = 0.4, dosing = _NeverWastes()), 10.0), (0.0, Inf), nothing)
        reps = 2_000
        vaccinated = [
            1 - only(EpiBranch._vaccinate!(StableRNG(i), c, 0.0, 1.0, [1], [1], [0]))
                for i in 1:reps
        ]
        @test abs(mean(vaccinated) - 0.4) < 4 * sqrt(0.4 * 0.6 / reps)
    end

    @testset "a campaign the counts cannot apply runs as individuals" begin
        model = BranchingProcess(
            Poisson(2.0), DiscreteNonParametric([7], [1.0]); population = Population(1_000)
        )
        rule(iv) = EpiBranch.count_rule(ModelSpec(model; interventions = [iv]))
        @test rule(mass()) === nothing
        @test rule(budget(mass(coverage = (rng, ind) -> 0.5), 100.0)) === nothing
        @test rule(Scheduled(budget(mass(), 100.0); start_after = ReportedCases(0))) === nothing
        @test rule(budget(mass(delay_to_immunity = 7.0), 100.0)) === nothing
        @test rule(budget(mass(leaky_efficacy = (rng, ind) -> 0.9), 100.0)) === nothing
        @test rule(budget(mass(), 100.0)) !== nothing
    end

    @testset "individual-based runs agree with the counts" begin
        n = 2_000
        gt = DiscreteNonParametric([2, 4, 6], [0.25, 0.5, 0.25])
        model = BranchingProcess(Poisson(2.0), gt; population = Population(n))
        reps = 150
        for (campaign, seed) in (
                (budget(mass(), 1_000.0), 7),
                (
                    Scheduled(
                        budget(mass(), 200.0; period = 4.0, unused_budget = ExpireUnused());
                        start_time = 12.0, end_time = 40.0
                    ), 11,
                ),
                (budget(mass(coverage = 0.5), 1_000.0), 13),
                # A binding budget goes to those who accept.
                (budget(mass(coverage = 0.5), 500.0), 17),
            )
            spec = ModelSpec(model; interventions = [campaign])
            rng = StableRNG(seed)
            # The default generation limit sends a run to the individual-based
            # simulation, and a different one to the counts.
            individual = [
                simulate(spec; n_initial = 10, max_time = 120.0, max_cases = 10^6, rng).cumulative_cases
                    for _ in 1:reps
            ]
            counts = [
                simulate(
                    spec; n_initial = 10, max_time = 120.0, max_cases = 10^6,
                    max_generations = 10_000, rng
                ).cumulative_cases for _ in 1:reps
            ]
            @test simulate(
                spec; n_initial = 10, max_time = 20.0, max_generations = 10_000, rng
            ) isa CountSimulationState
            se = sqrt(var(individual) / reps + var(counts) / reps)
            @test abs(mean(individual) - mean(counts)) < 4 * se
            # Both are well below the unvaccinated outbreak, which infects most of the
            # population.
            @test mean(individual) < 0.7 * n
        end
    end

    @testset "a campaign after a number of infections opens when the counts reach it" begin
        gt = DiscreteNonParametric([2, 4, 6], [0.25, 0.5, 0.25])
        model = BranchingProcess(Poisson(2.0), gt; population = Population(2_000))
        gated(n) = ModelSpec(
            model; interventions = [Scheduled(budget(mass(), 1_000.0); start_after_cases = n)]
        )
        run(spec, seed; max_time = 60.0) = simulate(
            spec; n_initial = 10, max_time, max_generations = 10_000, rng = StableRNG(seed)
        )
        @test EpiBranch.count_rule(gated(50)) !== nothing
        for seed in 1:5
            state = run(gated(50), seed)
            @test state isa CountSimulationState
            @test state.protected[1] > 0
            # Nobody is protected before the day the counts pass 50.
            open_day = findfirst(>=(50), cumsum(state.counts)) - 1
            early = run(gated(50), seed; max_time = float(open_day))
            @test early.protected[1] == 0
        end
        # A threshold the index cases already meet is a campaign from day 0.
        calendar = ModelSpec(model; interventions = [budget(mass(), 1_000.0)])
        @test run(gated(1), 3).counts == run(calendar, 3).counts
        # A threshold the run never reaches gives no doses.
        never = run(gated(10^6), 1)
        @test all(==(0), never.protected)
    end

    @testset "population_ledger is opt-in and read through wrappers" begin
        pop = Population(1_000)
        @test EpiBranch.population_ledger(mass(), pop) === nothing
        @test EpiBranch.population_ledger(budget(mass(), Inf), pop) === nothing
        @test EpiBranch.population_ledger(budget(mass(), 5.0), pop) !== nothing
        @test EpiBranch.population_ledger(
            Scheduled(budget(mass(), 5.0); start_time = 3.0), pop
        ) !== nothing
        @test EpiBranch.population_ledger(
            budget(Scheduled(mass(); start_time = 3.0), 5.0), pop
        ) !== nothing
    end

    @testset "a wrapper may store the wrapped intervention under any name" begin
        pop = Population(1_000)
        wrapped = _InnerWrapper(budget(mass(), 5.0))
        @test EpiBranch.wrapped_intervention(wrapped) isa CapacityConstrained
        @test EpiBranch.population_ledger(wrapped, pop) !== nothing
    end

    @testset "doses_between reads the doses of the periods begun in an interval" begin
        weekly = budget(mass(), 10.0; period = 7.0)
        @test EpiBranch.doses_between(weekly, 0.0, 7.0) == 10
        @test EpiBranch.doses_between(weekly, 0.0, 7.5) == 20
        @test EpiBranch.doses_between(weekly, 7.0, 21.0) == 20
        @test EpiBranch.doses_between(weekly, 3.0, 5.0) == 0
        @test EpiBranch.doses_between(budget(mass(), 25.0), 0.0, 1.0) == 25
        @test EpiBranch.doses_between(budget(mass(), 25.0), -1.0, 0.0) == 0
        scheduled = budget(mass(), Steps([7.0], [4.0, 9.0]); period = 7.0)
        @test EpiBranch.doses_between(scheduled, 0.0, 14.0) == 13
        grouped = budget(mass(), PerGroup("a" => 3.0, "b" => 8.0); period = 7.0)
        @test EpiBranch.doses_between(grouped, 0.0, 14.0; group = "b") == 16
        @test_throws ArgumentError EpiBranch.doses_between(grouped, 0.0, 14.0)
        unlimited = budget(mass(), Inf; period = 7.0)
        @test EpiBranch.doses_between(unlimited, 0.0, 7.0) == Inf
        @test EpiBranch.doses_between(unlimited, 7.0, 21.0) == Inf
        @test EpiBranch.doses_between(unlimited, 3.0, 5.0) == 0
        @test EpiBranch.doses_between(budget(mass(), Inf), 0.0, 1.0) == Inf
        @test EpiBranch.doses_between(budget(mass(), Inf), 1.0, 2.0) == 0
        @test EpiBranch.doses_between(weekly, 0.0, 7.0) isa Float64
        @test EpiBranch.doses_between(weekly, 3.0, 5.0) isa Float64
        @test EpiBranch.doses_between(unlimited, 0.0, 7.0) isa Float64
        @test EpiBranch.doses_between(unlimited, 3.0, 5.0) isa Float64
    end

    @testset "a ledger answers by the time asked, in any order" begin
        model = BranchingProcess(Poisson(2.0), Gamma(2.0, 2.0); population = Population(1_000))
        campaign = Scheduled(
            budget(mass(), 300.0; period = 5.0, unused_budget = ExpireUnused());
            start_time = 10.0, end_time = 30.0
        )
        state = simulate(
            ModelSpec(model; interventions = [campaign]); n_initial = 1,
            max_generations = 1, rng = StableRNG(3)
        )
        ledger = EpiBranch.population_ledger(campaign, model.population)
        @test ledger !== nothing
        share(t) = EpiBranch.protected_share(ledger, state, 1, t)
        late = share(50.0)
        @test late > 0
        @test share(5.0) == 0
        @test share(10.0) == 0
        @test 0 < share(12.0) < late
        @test share(50.0) == late
    end

    @testset "a period's doses leave out the cases infected after it" begin
        model = BranchingProcess(Poisson(3.0), Gamma(2.0, 2.0); population = Population(100))
        campaign = budget(mass(dosing = _NeverWastes()), 90.0)
        state = simulate(model; n_initial = 1, max_generations = 4, rng = StableRNG(5))
        @test state.cumulative_cases > 20
        ledger = EpiBranch.population_ledger(campaign, model.population)
        # Only the first case is infected when the doses are given.
        @test EpiBranch.protected_share(ledger, state, 1, 1.0e3) * 100 == 90
    end

    @testset "without a population or a limit each person is dosed in turn" begin
        open_model = BranchingProcess(Poisson(2.0), Gamma(2.0, 2.0))
        state = simulate(
            ModelSpec(open_model; interventions = [budget(mass(), 5.0)]);
            n_initial = 10, max_generations = 3, rng = StableRNG(1)
        )
        @test count(is_vaccinated, individuals(state)) == 5
        closed = BranchingProcess(Poisson(2.0), Gamma(2.0, 2.0); population = Population(500))
        state = simulate(
            ModelSpec(closed; interventions = [budget(mass(), Inf)]);
            n_initial = 10, max_generations = 3, rng = StableRNG(1)
        )
        @test !haskey(state.scratch, :_mass_ledgers)
        @test any(is_vaccinated, individuals(state))
    end

    @testset "an individual-based run continues without redosing" begin
        campaign = budget(mass(), 1_000.0)
        model = BranchingProcess(Poisson(2.0), Gamma(2.0, 2.0); population = Population(2_000))
        spec = ModelSpec(model; interventions = [campaign])
        state = simulate(spec; n_initial = 10, max_time = 8.0, max_cases = 10^6, rng = StableRNG(2))
        @test state.continuation !== nothing
        state = simulate(spec, state; max_time = 40.0)
        @test !any(ind -> get(ind.state, :vaccinated, false), individuals(state))
        @test only(state.scratch[:_mass_ledgers]).used == [1_000]
        @test only(state.scratch[:_mass_ledgers]).history[end][1] <= 1_000
    end
end

# A model written against `contacts_of` that creates its own contacts and has
# a population.
struct _MintedPopulation <: EpiBranch.TransmissionModel
    k::Int
    size::Int
end
EpiBranch.population_size(m::_MintedPopulation) = Population(m.size)
function EpiBranch.contacts_of(m::_MintedPopulation, parent, state::EpiBranch.SimulationState)
    return [
        (
            t = parent.infection_time + rand(state.rng);
            (EpiBranch.make_contact!(state, parent, t), t)
        )
            for _ in 1:(m.k)
    ]
end

@testset "A budgeted MassVaccination protects people on a contacts_of model" begin
    model = _MintedPopulation(3, 400)
    campaign = CapacityConstrained(
        MassVaccination(; leaky_efficacy = 1.0, eligibility_time = 0.0); budget_per_period = 380.0
    )
    run(ivs, seed) = simulate(
        ModelSpec(model; interventions = ivs); n_initial = 2,
        max_generations = 5, rng = StableRNG(seed)
    )
    cases(state) = count(is_infected, individuals(state))
    open_sizes = [cases(run([], i)) for i in 1:30]
    vaccinated = [run([campaign], i) for i in 1:30]
    @test all(s -> haskey(s.scratch, :_mass_ledgers), vaccinated)
    @test mean(cases.(vaccinated)) < 0.5 * mean(open_sizes)
end
