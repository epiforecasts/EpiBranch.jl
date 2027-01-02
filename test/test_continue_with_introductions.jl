using Distributions
using Random
using StableRNGs
using Statistics

# A person with partial protection: a block no hazard can be listed for.
struct PartialBlock <: EpiBranch.AbstractIntervention end
EpiBranch.has_competing_risk(::PartialBlock) = true
EpiBranch.competing_risk(::PartialBlock, parent, contact, state) =
    Risk(block_probability = 0.5)

@testset "continue_with_infections! with an IntroductionHazard" begin
    recover(d) = [Transition(:recovered; from = :infection, delay = d, terminal = true)]
    infected_ids(state) = [i.id for i in individuals(state) if is_infected(i)]

    # A paused run in which none of `waiting` is infected yet.
    function paused(model, waiting; initial_cases, max_time, seeds = 1:200)
        for seed in seeds
            state = simulate(model; initial_cases, max_time, rng = StableRNG(seed))
            state.continuation === nothing && continue
            all(id -> !is_infected(individuals(state)[id]), waiting) && return state
        end
        error("no run leaves $waiting uninfected")
    end

    @testset "a person with no listed contact is reached, and the hazard is theirs alone" begin
        # Persons 1-3 are a household; persons 4-6 have no contacts and are the only ones with an
        # introduction hazard.
        adjacency = [[2, 3], [1, 3], [1, 2], Int[], Int[], Int[]]
        alpha = 0.05
        model = ModelSpec(
            NetworkProcess(
                adjacency, Exponential(5.0);
                introductions = IntroductionHazard(
                    rate = (j, person) -> j > 3 ? alpha : 0.0, until = 60.0
                )
            ); progression = recover(100.0)
        )
        group_of(ind) = ind.id <= 3 ? :a : :b
        state = paused(model, 4:6; initial_cases = [1], max_time = 1.0)
        levels = continue_with_infections!(
            model, state, Dict(:b => 1); max_time = 3.0, group = group_of
        )
        new = filter(i -> is_infected(i) && i.infection_time > 1.0, individuals(state))
        introduced = filter(i -> i.id > 3, new)
        @test length(introduced) == 1
        ind = only(introduced)
        @test 1.0 < ind.infection_time <= 3.0
        @test ind.state[:infection_route] === :external
        @test ind.parent_id == 0
        # Three people at risk through the hazard alone; the hazard of the person infected at
        # `tau` stops there.
        tau = ind.infection_time
        @test levels.at_risk[:b] == 3
        @test levels.hazard[:b] ≈ alpha * (3 * (tau - 1.0) + 2 * (3.0 - tau))
        @test levels.level[:b] ≈ 1 / levels.hazard[:b]
        @test state.continuation.max_time == 3.0
    end

    @testset "the time of an introduction is placed by the hazard within the step" begin
        # Person 2 has no contact, and only an introduction reaches them. Person 3 keeps the run
        # alive through a contact that practically never happens. With one infection in the
        # step the time has the density of the hazard there: uniform for a constant one, and
        # confined to the days the rate is on for a schedule.
        adjacency = [[3], Int[], [1]]
        group_of(ind) = ind.id == 2 ? :x : :y
        model(rate) = ModelSpec(
            NetworkProcess(
                adjacency, Exponential(1.0e9);
                introductions = IntroductionHazard(rate = (j, person) -> j == 2 ? rate : 0.0, until = 40.0)
            ); progression = recover(100.0)
        )
        function times_of(rate, t0, t1; draws = 2000)
            spec = model(rate)
            state = paused(spec, [2]; initial_cases = [1], max_time = t0)
            rng = StableRNG(11)
            out = Float64[]
            for _ in 1:draws
                work = copy(state)
                work.rng = rng
                continue_with_infections!(spec, work, Dict(:x => 1); max_time = t1, group = group_of)
                push!(out, individuals(work)[2].infection_time)
            end
            return out
        end
        constant = times_of(0.4, 1.0, 2.5)
        @test mean(constant) ≈ 1.75 atol = 0.03
        @test var(constant) ≈ 1.5^2 / 12 atol = 0.03
        @test all(t -> 1.0 < t <= 2.5, constant)
        scheduled = times_of(Steps([2.0, 3.0], [0.0, 0.4, 0.0]), 1.0, 4.0)
        @test all(t -> 2.0 <= t <= 3.0, scheduled)
        @test mean(scheduled) ≈ 2.5 atol = 0.03
    end

    @testset "an introduction competes with a listed contact for the infection" begin
        # Persons 2 and 3 both face the hazard 0.3: person 2 through their contact with person
        # 1 and person 3 through an introduction. Each is the one infected half the time.
        rate = 0.3
        model = ModelSpec(
            NetworkProcess(
                [[2], [1], Int[]], Exponential(1 / rate);
                introductions = IntroductionHazard(
                    rate = (j, person) -> j == 3 ? rate : 0.0, until = 40.0
                )
            ); progression = recover(100.0)
        )
        state = paused(model, [2, 3]; initial_cases = [1], max_time = 1.0)
        rng = StableRNG(5)
        by_introduction = 0
        draws = 800
        for _ in 1:draws
            work = copy(state)
            work.rng = rng
            continue_with_infections!(model, work, Dict(:all => 1); max_time = 3.0, group = Returns(:all))
            by_introduction += is_infected(individuals(work)[3])
            @test is_infected(individuals(work)[2]) != is_infected(individuals(work)[3])
        end
        @test by_introduction / draws ≈ 0.5 atol = 0.07
    end

    @testset "an introduction shared by everyone adds to the contacts of each group" begin
        model = ModelSpec(
            NetworkProcess(
                [[2], [1], [4], [3]], Exponential(1 / 0.2);
                introductions = IntroductionHazard(rate = 0.05, until = 40.0)
            ); progression = recover(100.0)
        )
        state = paused(model, 2:4; initial_cases = [1], max_time = 1.0)
        levels = continue_with_infections!(
            model, state, Dict(:near => 1); max_time = 2.0,
            group = ind -> ind.id == 2 ? :near : :far
        )
        # Person 2 has the contact and the introduction, persons 3 and 4 the introduction only.
        tau = individuals(state)[2].infection_time
        @test levels.hazard[:near] ≈ (0.2 + 0.05) * (tau - 1.0)
        @test levels.hazard[:far] ≈ 2 * 0.05
        @test levels.at_risk == Dict(:near => 1, :far => 2)
    end

    @testset "a run carries on from the step with the introductions redrawn" begin
        # Five hundred people with no contacts and introduction times from a Gamma law. A step
        # with no infections leaves each of them uninfected at t1, so the share introduced by t2
        # is (F(t2) - F(t1)) / (1 - F(t1)).
        n = 500
        law = Gamma(3.0, 2.0)
        t0, t1, t2 = 2.0, 3.5, 6.0
        adjacency = [i == 1 ? [2] : (i == 2 ? [1] : Int[]) for i in 1:n]
        model = ModelSpec(
            NetworkProcess(
                adjacency, Exponential(1.0e9);
                introductions = IntroductionHazard(rate = law, until = 30.0)
            ); progression = recover(100.0)
        )
        expected = (cdf(law, t2) - cdf(law, t1)) / (1 - cdf(law, t1))
        state = simulate(model; initial_cases = [1], max_time = t0, rng = StableRNG(3))
        waiting = [i.id for i in individuals(state) if !is_infected(i) && i.id > 2]
        @test length(waiting) > 100
        stepped = copy(state)
        continue_with_infections!(
            model, stepped, Dict(:all => 0); max_time = t1, group = Returns(:all)
        )
        @test stepped.continuation.introduction == state.continuation.introduction
        simulate(model, stepped; max_time = t2)
        infected = count(id -> is_infected(individuals(stepped)[id]), waiting)
        @test infected / length(waiting) ≈ expected atol = 0.07
        routes = [
            individuals(stepped)[id].state[:infection_route]
                for id in waiting if is_infected(individuals(stepped)[id])
        ]
        @test all(==(:external), routes)
        late = [
            individuals(stepped)[id].infection_time
                for id in waiting if is_infected(individuals(stepped)[id])
        ]
        @test all(t -> t1 < t <= t2, late)
    end

    @testset "a step that places infections leaves the rest of the run to continue" begin
        n = 400
        law = Exponential(1 / 0.08)
        adjacency = [i == 1 ? [2] : (i == 2 ? [1] : Int[]) for i in 1:n]
        model = ModelSpec(
            NetworkProcess(
                adjacency, Exponential(1.0e9);
                introductions = IntroductionHazard(rate = 0.08, until = 40.0)
            ); progression = recover(100.0)
        )
        state = simulate(model; initial_cases = [1], max_time = 2.0, rng = StableRNG(8))
        waiting = count(i -> !is_infected(i), individuals(state))
        continue_with_infections!(
            model, state, Dict(:all => 10); max_time = 3.0, group = Returns(:all)
        )
        placed = count(i -> is_infected(i) && 2.0 < i.infection_time <= 3.0, individuals(state))
        @test placed == 10
        simulate(model, state; max_time = 6.0)
        later = count(i -> is_infected(i) && 3.0 < i.infection_time <= 6.0, individuals(state))
        # Each of the people left at day 3 is introduced in the next three days with
        # probability 1 - exp(-0.08 * 3).
        left = waiting - 10
        @test later / left ≈ 1 - exp(-0.08 * 3) atol = 0.07
    end

    @testset "a person fully protected from the start is not at risk, and a block that cannot be listed is refused" begin
        # Only person 3 is vaccinated, with a dose that protects for good.
        vaccinated = ModelSpec(
            NetworkProcess(
                [[2], [1], Int[]], Exponential(1.0e9);
                introductions = IntroductionHazard(rate = 0.3, until = 40.0)
            ); progression = recover(100.0),
            interventions = [
                MassVaccination(
                    eligibility_time = (rng, ind) -> ind.id == 3 ? 0.0 : Inf, coverage = 1.0,
                    leaky_efficacy = 1.0, all_or_nothing_efficacy = 1.0, delay_to_immunity = 0.0
                ),
            ]
        )
        state = paused(vaccinated, 2:3; initial_cases = [1], max_time = 1.0)
        levels = continue_with_infections!(
            vaccinated, state, Dict(:all => 1); max_time = 2.0, group = Returns(:all)
        )
        @test levels.at_risk[:all] == 1
        @test is_infected(individuals(state)[2])
        @test !is_infected(individuals(state)[3])

        partial = ModelSpec(
            NetworkProcess(
                [[2], [1], Int[]], Exponential(1 / 0.3);
                introductions = IntroductionHazard(rate = 0.3, until = 40.0)
            ); progression = recover(100.0), interventions = [PartialBlock()]
        )
        state = paused(partial, 2:3; initial_cases = [1], max_time = 1.0)
        @test_throws ArgumentError continue_with_infections!(
            partial, state, Dict(:all => 1); max_time = 2.0, group = Returns(:all)
        )
    end

    @testset "under mass action a group with no contacts is reached by the introduction" begin
        # Group :a mixes with itself and not with :b, which only the hazard reaches.
        model = ModelSpec(
            MixingProcess(;
                population = Population([50, 50]), mixing_by = (:age_band,),
                mixing = FrequencyDependent([2.0 0.0; 0.0 0.0]),
                introductions = IntroductionHazard(
                    rate = (j, person) -> j > 50 ? 0.02 : 0.0, until = 40.0
                )
            ); progression = recover(8.0)
        )
        group_of(ind) = ind.state[:age_band]
        state = paused(model, 51:60; initial_cases = [1], max_time = 2.0)
        levels = continue_with_infections!(
            model, state, Dict(1 => 1, 2 => 2); max_time = 4.0, group = group_of
        )
        new = filter(i -> is_infected(i) && i.infection_time > 2.0, individuals(state))
        introduced = filter(i -> i.id > 50, new)
        @test length(introduced) == 2
        @test all(i -> i.state[:infection_route] === :external && i.parent_id == 0, introduced)
        @test levels.at_risk[2] == count(i -> !is_infected(i) || i.infection_time > 2.0, individuals(state)[51:100])
        @test simulate(model, state; max_time = 6.0).cumulative_cases >= length(new)
    end

    @testset "given infections name an infector, and introduced cases are refused" begin
        model = ModelSpec(
            NetworkProcess(
                [[2], [1], Int[]], Exponential(1 / 0.3);
                introductions = IntroductionHazard(rate = 0.1, until = 40.0)
            ); progression = recover(100.0)
        )
        state = paused(model, 2:3; initial_cases = [1], max_time = 1.0)
        @test_throws ArgumentError continue_with_infections!(
            model, state, [(id = 3, time = 1.5, infector = 0)]; max_time = 2.0
        )
        continue_with_infections!(
            model, state, [(id = 2, time = 1.5, infector = 1)]; max_time = 2.0
        )
        @test individuals(state)[2].parent_id == 1
        cases = ModelSpec(
            NetworkProcess(
                [[2], [1], Int[]], Exponential(1 / 0.3);
                introductions = IntroducedCases(rate = 0.5, until = 40.0)
            ); progression = recover(100.0)
        )
        arrivals = paused(cases, 2:3; initial_cases = [1], max_time = 1.0)
        @test_throws ArgumentError continue_with_infections!(
            cases, arrivals, Dict(:all => 1); max_time = 2.0, group = Returns(:all)
        )
    end
end

@testset "a group's pending pairs take a pair whose law has another type" begin
    pair(law, infector) = EpiBranch._PendingPair(infector, 2, law, 0.0, 5.0, 1.0, :a)
    ps = [pair(Exponential(2.0), 1)]
    both = EpiBranch._push_pair(ps, pair(Gamma(2.0, 1.0), 0))
    @test length(both) == 2
    @test [p.infector for p in both] == [1, 0]
    @test EpiBranch._push_pair(both, pair(Weibull(2.0, 1.0), 3)) |> length == 3
    @test length(EpiBranch._push_pair(ps, pair(Exponential(3.0), 4))) == 2
end

@testset "an action applied mid-step rebuilds the introduction of the person it changes" begin
    adjacency = [[mod1(i + d, 200) for d in (-2, -1, 1, 2)] for i in 1:200]
    model = ModelSpec(
        NetworkProcess(
            adjacency, Exponential(5.0); from = :onset, until = (:recovered,),
            introductions = IntroductionHazard(rate = 0.002, until = 60.0)
        );
        progression = [
            Transition(:onset; from = :infection, delay = Gamma(2, 1)),
            Transition(:recovered; from = :onset, delay = 6.0, terminal = true),
        ],
        interventions = [
            ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.1), FlagOnly(follow_up = 21.0)),
            RingVaccination(
                leaky_efficacy = 0.0, all_or_nothing_efficacy = 1.0, coverage = 0.5,
                delay_to_immunity = 0.5
            ),
        ]
    )
    for seed in 1:3
        state = simulate(model; n_initial = 3, max_time = 4.0, rng = StableRNG(seed))
        before = state.cumulative_cases
        levels = continue_with_infections!(
            model, state, Dict(:all => 6); max_time = 6.0, group = Returns(:all)
        )
        @test state.cumulative_cases == before + 6
        @test levels.hazard[:all] > 0
        @test levels.at_risk[:all] > 0
        @test state.continuation.max_time == 6.0
    end
end
