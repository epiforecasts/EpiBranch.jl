using Distributions
using DataFrames
using Statistics
using StableRNGs

@testset "state_from_cases from observed cases" begin
    model = BranchingProcess(Poisson(1.5), Gamma(2.5, 2.0))
    cases = DataFrame(
        id = ["a", "b", "c", "d"], parent_id = [missing, "a", "a", "b"],
        infection_time = [0.0, 3.1, 4.6, 7.2],
    )

    @testset "the table becomes the state at `now`" begin
        state = state_from_cases(model, cases; rng = StableRNG(1))
        @test state isa SimulationState
        @test state.cumulative_cases == 4
        @test [ind.parent_id for ind in state.individuals[1:4]] == [0, 1, 1, 2]
        @test [ind.generation for ind in state.individuals[1:4]] == [0, 1, 1, 2]
        @test [ind.infection_time for ind in state.individuals[1:4]] == cases.infection_time
        @test state.individuals[1].secondary_case_ids[1:2] == [2, 3]
        @test state.max_infection_time == 7.2
        @test !state.extinct
    end

    @testset "it is continued by simulate" begin
        state = state_from_cases(model, cases; rng = StableRNG(2))
        simulate(model, state; max_time = 60.0)
        @test state.cumulative_cases >= 4
        @test [ind.infection_time for ind in state.individuals[1:4]] == cases.infection_time
        later = [ind for ind in state.individuals[5:end] if is_infected(ind)]
        @test all(ind.infection_time > 7.2 for ind in later)
        @test all(ind.parent_id in 1:state.cumulative_cases for ind in later)
    end

    @testset "known offspring are all a case has made by `now`" begin
        # An old case with no listed offspring has made none by `now`. With
        # nearly all of the generation-time distribution behind it, it makes
        # no more.
        one_case = DataFrame(infection_time = [0.0])
        for seed in 1:20
            state = state_from_cases(model, one_case; now = 200.0, rng = StableRNG(seed))
            simulate(model, state; max_time = 400.0)
            @test state.cumulative_cases == 1
        end
    end

    @testset "later contacts follow the offspring law given those seen" begin
        # Exponential generation time and Poisson offspring: with none seen by
        # `now`, the later contacts are Poisson with mean R * P(T > now).
        R, mean_gt, now = 0.8, 2.0, 1.0
        m = BranchingProcess(Poisson(R), Exponential(mean_gt))
        one_case = DataFrame(infection_time = [0.0])
        rng = StableRNG(3)
        n = 4000
        children = map(1:n) do _
            state = state_from_cases(m, one_case; now, rng)
            simulate(m, state; max_time = 1000.0, rng)
            count(
                i -> is_infected(state.individuals[i]) &&
                    state.individuals[i].parent_id == 1, 2:length(state.individuals)
            )
        end
        expected = R * exp(-now / mean_gt)
        @test isapprox(mean(children), expected; atol = 4 * sqrt(expected / n))
    end

    @testset "later contacts do not depend on the number already listed" begin
        # With Poisson offspring, contacts after `now` are independent of
        # those before it. The mean is R * P(T > now) whatever is listed.
        R, mean_gt, now = 0.8, 2.0, 1.0
        m = BranchingProcess(Poisson(R), Exponential(mean_gt))
        expected = R * exp(-now / mean_gt)
        for listed in (1, 3)
            listed_cases = DataFrame(
                infection_time = fill(0.5, listed + 1) .* [0.0; ones(listed)],
                parent_id = [missing; fill(1, listed)]
            )
            rng = StableRNG(10 + listed)
            n = 4000
            later = map(1:n) do _
                state = state_from_cases(m, listed_cases; now, rng)
                simulate(m, state; max_time = 1000.0, rng)
                count(
                    i -> is_infected(state.individuals[i]) &&
                        state.individuals[i].parent_id == 1,
                    (listed + 2):length(state.individuals)
                )
            end
            @test isapprox(mean(later), expected; atol = 4 * sqrt(expected / n))
        end
    end

    @testset "listed offspring the model makes very unlikely are an error" begin
        many = DataFrame(
            infection_time = [0.0; fill(0.5, 12)], parent_id = [missing; fill(1, 12)]
        )
        m = BranchingProcess(Poisson(0.05), Exponential(2.0))
        @test_throws ArgumentError state_from_cases(m, many; rng = StableRNG(1))
    end

    @testset "an isolated case infects no one after isolation" begin
        iso = DataFrame(
            infection_time = [0.0, 1.0], isolation_time = [1.5, missing],
            parent_id = [missing, 1]
        )
        m = BranchingProcess(Poisson(5.0), Gamma(2.5, 2.0))
        for seed in 1:10
            state = state_from_cases(m, iso; now = 2.0, rng = StableRNG(seed))
            simulate(m, state; max_time = 30.0)
            kids = [
                i for i in 3:length(state.individuals)
                    if is_infected(state.individuals[i]) && state.individuals[i].parent_id == 1
            ]
            @test isempty(kids)
        end
    end

    @testset "a ModelSpec carries its layers, and onset is used as observed" begin
        spec = ModelSpec(
            model;
            attributes = clinical_presentation(incubation_period = LogNormal(1.6, 0.5)),
            interventions = [Isolation(delay = 1.0, duration = Inf)],
        )
        with_onset = DataFrame(
            infection_time = [0.0, 2.0], parent_id = [missing, 1],
            onset_time = [4.0, missing],
        )
        state = state_from_cases(spec, with_onset; rng = StableRNG(4))
        @test onset_time(state.individuals[1]) == 4.0
        simulate(spec, state; max_time = 30.0)
        @test state.cumulative_cases >= 2
    end

    @testset "a case with no onset has none before `now`" begin
        inc = LogNormal(1.5, 0.5)
        now = 6.0
        one_case = DataFrame(infection_time = [0.0], onset_time = [missing])
        n = 2000
        draws(spec) = map(1:n) do s
            ind = state_from_cases(spec, one_case; now, rng = StableRNG(s)).individuals[1]
            (ind.state[:asymptomatic], incubation_period(ind), onset_time(ind))
        end

        symptomatic = draws(
            ModelSpec(model; attributes = clinical_presentation(incubation_period = inc))
        )
        @test all(d -> d[3] > now, symptomatic)
        ref = truncated(inc; lower = now)
        incs = [d[2] for d in symptomatic]
        for q in (0.1, 0.25, 0.5, 0.75, 0.9)
            @test isapprox(
                count(<=(quantile(ref, q)), incs) / n, q; atol = 4 * sqrt(q * (1 - q) / n)
            )
        end

        # An asymptomatic case also shows no onset, so it remains possible, with
        # the posterior probability given no onset by `now`.
        pa = 0.3
        mixed = draws(
            ModelSpec(
                model;
                attributes = clinical_presentation(
                    incubation_period = inc, prob_asymptomatic = pa
                )
            )
        )
        @test all(d -> d[1] || d[3] > now, mixed)
        post = pa / (pa + (1 - pa) * ccdf(inc, now))
        @test isapprox(
            count(d -> d[1], mixed) / n, post; atol = 4 * sqrt(post * (1 - post) / n)
        )
    end

    @testset "without an onset_time column the incubation period is not conditioned" begin
        inc = LogNormal(1.5, 0.5)
        spec = ModelSpec(
            model; attributes = clinical_presentation(incubation_period = inc)
        )
        cases = DataFrame(infection_time = [0.0])
        n = 2000
        incs = [
            incubation_period(
                    state_from_cases(spec, cases; now = 6.0, rng = StableRNG(s)).individuals[1]
                ) for s in 1:n
        ]
        for q in (0.25, 0.5, 0.75)
            @test isapprox(
                count(<=(quantile(inc, q)), incs) / n, q; atol = 4 * sqrt(q * (1 - q) / n)
            )
        end
    end

    @testset "a listed onset overrides the asymptomatic draw" begin
        spec = ModelSpec(
            model;
            attributes = clinical_presentation(
                incubation_period = LogNormal(1.6, 0.5), prob_asymptomatic = 1.0
            ),
        )
        cases = DataFrame(
            infection_time = [0.0, 2.0], parent_id = [missing, 1],
            onset_time = [4.0, missing],
        )
        state = state_from_cases(spec, cases; rng = StableRNG(4))
        @test !is_asymptomatic(state.individuals[1])
        @test onset_time(state.individuals[1]) == 4.0
        @test is_asymptomatic(state.individuals[2])
        @test isnan(onset_time(state.individuals[2]))
    end

    @testset "a listed onset is symptomatic for traits drawn from it" begin
        spec = ModelSpec(
            model;
            attributes = [
                clinical_presentation(
                    incubation_period = LogNormal(1.6, 0.5), prob_asymptomatic = 1.0
                ),
                transmission_traits(
                    infectiousness = (rng, ind) -> ind.state[:asymptomatic] ? 0.5 : 1.0
                ),
            ],
        )
        cases = DataFrame(
            infection_time = [0.0, 2.0], parent_id = [missing, 1],
            onset_time = [4.0, missing],
        )
        state = state_from_cases(spec, cases; rng = StableRNG(4))
        @test state.individuals[1].infectiousness == 1.0
        @test state.individuals[2].infectiousness == 0.5
    end

    @testset "invalid tables are refused" begin
        @test_throws ArgumentError state_from_cases(model, DataFrame(x = [1.0]))
        @test_throws ArgumentError state_from_cases(
            model, DataFrame(infection_time = [0.0], parent_id = [7])
        )
        @test_throws ArgumentError state_from_cases(
            model, DataFrame(infection_time = [0.0, 1.0], parent_id = [2, 1])
        )
        @test_throws ArgumentError state_from_cases(
            model, DataFrame(infection_time = [0.0, 5.0]); now = 2.0
        )
        @test_throws ArgumentError state_from_cases(
            model,
            DataFrame(
                parent_id = [missing, 1], infection_time = [0.0, 5.0],
                isolation_time = [2.0, missing]
            )
        )
        @test_throws ArgumentError state_from_cases(
            model, DataFrame(infection_time = [0.0], other = [1])
        )
        two_windows = BranchingProcess(
            (
                Infectiousness(Poisson(1.0); kernel = Gamma(2, 1)),
                Infectiousness(Poisson(1.0); kernel = Gamma(2, 1), name = :b),
            )
        )
        @test_throws ArgumentError state_from_cases(
            two_windows,
            DataFrame(infection_time = [0.0, 1.0], parent_id = [missing, 1])
        )
        @test_throws ArgumentError state_from_cases(
            two_windows,
            DataFrame(
                infection_time = [0.0, 1.0], parent_id = [missing, 1],
                window = [missing, :c]
            )
        )
        @test_throws ArgumentError state_from_cases(
            BranchingProcess(
                (rng, ind) -> [1, 1], Gamma(2, 1); n_types = 2
            ),
            DataFrame(infection_time = [0.0])
        )
    end
end

@testset "state_from_cases reads a window and a type column" begin
    # A window that makes no contacts cannot have made an observed one, and a
    # window that does can: the rows are conditioned on per window.
    two_windows = BranchingProcess(
        (
            Infectiousness(Poisson(0.9); kernel = Gamma(2, 1), name = :a),
            Infectiousness(Poisson(0.0); kernel = Gamma(2, 1), name = :b),
        )
    )
    rows(w) = DataFrame(
        infection_time = [0.0, 2.0], parent_id = [missing, 1], window = [missing, w]
    )
    state = state_from_cases(two_windows, rows(:a); rng = StableRNG(1))
    @test state.cumulative_cases == 2
    @test state.individuals[1].secondary_case_ids == [2]
    @test state_from_cases(two_windows, rows(1); rng = StableRNG(1)).cumulative_cases == 2
    @test_throws "implausible" state_from_cases(two_windows, rows(:b); rng = StableRNG(1))
    @test simulate(two_windows, state; max_time = 20.0, rng = StableRNG(2)) isa SimulationState

    # Only type 1 makes contacts, and only of type 1, so a type 2 row is
    # implausible and every contact drawn after `now` is of type 1 too.
    typed = BranchingProcess(
        (rng, ind) -> [ind.id == 1 ? 4 : 0, 0], Gamma(2, 1); n_types = 2
    )
    cases(t) = DataFrame(
        infection_time = [0.0, 2.0], parent_id = [missing, 1], type = [1, t]
    )
    state = state_from_cases(typed, cases(1); now = 3.0, rng = StableRNG(3))
    @test [individual_type(i) for i in state.individuals[1:2]] == [1, 1]
    @test_throws "implausible" state_from_cases(typed, cases(2); rng = StableRNG(3))
    @test_throws ArgumentError state_from_cases(typed, cases(3); rng = StableRNG(3))
    state = state_from_cases(typed, cases(1); now = 3.0, rng = StableRNG(3))
    later = simulate(typed, state; max_time = 40.0, rng = StableRNG(4))
    # Of the four contacts of the first case, one is listed and three fall after `now`.
    @test length(later.individuals) == 5
    @test all(i -> individual_type(i) == 1, later.individuals)
    labelled = BranchingProcess(
        (rng, ind) -> [rand(rng, Poisson(0.9)), 0], Gamma(2, 1);
        n_types = 2, population = Population([1000, 1000]), type_labels = ["child", "adult"]
    )
    named = DataFrame(infection_time = [0.0, 2.0], parent_id = [missing, 1], type = ["child", "child"])
    @test state_from_cases(labelled, named; rng = StableRNG(3)).cumulative_cases == 2
end

@testset "state_from_cases seeds the named hosts of a fixed population" begin
    sir = [Transition(:recovered; from = :infection, rate = 0.2, terminal = true)]
    still = Exponential(1.0e9)
    cases = DataFrame(id = [12, 31, 5], infection_time = [0.0, 1.5, 2.0])
    models = Dict(
        :homogeneous => HomogeneousProcess(; transmission_rate = 0.0, population_size = 40),
        :mixing => MixingProcess(; population_size = 40, rate = (a, b) -> 0.0),
        :network => NetworkProcess([[mod1(i + 1, 40)] for i in 1:40], still),
        :household => HouseholdProcess(fill(4, 10), still),
        :routed => RoutedNetwork(
            [RouteWindow(:ring; kernel = still, reach = [[mod1(i + 1, 40)] for i in 1:40])]
        ),
    )
    @testset "$name" for (name, process) in models
        spec = ModelSpec(process; progression = sir)
        state = state_from_cases(spec, cases; now = 4.0, rng = StableRNG(1))
        infected = filter(i -> get(i.state, :infected, false), individuals(state))
        @test Dict(i.id => i.infection_time for i in infected) ==
            Dict(12 => 0.0, 31 => 1.5, 5 => 2.0)
        @test all(i -> i.state[:index], infected)
        # The state is cut at `now` and continues from it.
        later = simulate(spec, state; max_time = 30.0, rng = StableRNG(2))
        @test count(i -> get(i.state, :infected, false), individuals(later)) == 3
    end

    @testset "no host outside the table is infected by `now`" begin
        spec = ModelSpec(
            HomogeneousProcess(; transmission_rate = 0.3, population_size = 200);
            progression = sir
        )
        infected(state) = filter(i -> get(i.state, :infected, false), individuals(state))
        for seed in 1:20
            state = state_from_cases(spec, cases; now = 2.5, rng = StableRNG(seed))
            @test Set(i.id for i in infected(state)) == Set(cases.id)
        end
        # The model still infects other hosts after `now`.
        later = simulate(
            spec, state_from_cases(spec, cases; now = 2.5, rng = StableRNG(1));
            max_time = 40.0, rng = StableRNG(2)
        )
        @test length(infected(later)) > 3
        @test all(i -> i.infection_time > 2.5, filter(i -> !(i.id in cases.id), infected(later)))
    end

    @testset "a table that is implausible under the model is an error" begin
        spec = ModelSpec(
            HomogeneousProcess(; transmission_rate = 50.0, population_size = 40);
            progression = sir
        )
        @test_throws "implausible" state_from_cases(spec, cases; now = 6.0, rng = StableRNG(1))
    end

    @testset "parent_id, onset_time and isolation_time" begin
        spec = ModelSpec(models[:homogeneous]; progression = sir)
        tree = DataFrame(
            id = [12, 31, 5], parent_id = [missing, 12, 31], infection_time = [0.0, 1.5, 2.0]
        )
        state = state_from_cases(spec, tree; now = 4.0, rng = StableRNG(1))
        @test [state.individuals[i].parent_id for i in (12, 31, 5)] == [0, 12, 31]
        @test [state.individuals[i].generation for i in (12, 31, 5)] == [0, 1, 2]
        @test state.individuals[12].secondary_case_ids == [31]
        @test [state.individuals[i].state[:index] for i in (12, 31, 5)] == [true, false, false]
        @test state.individuals[5].chain_id == state.individuals[12].chain_id

        @test_throws "infected after" state_from_cases(
            spec, DataFrame(id = [1, 2], parent_id = [2, missing], infection_time = [0.0, 1.0])
        )
        @test_throws "not in cases" state_from_cases(
            spec, DataFrame(id = [1, 2], parent_id = [9, missing], infection_time = [0.0, 1.0])
        )
        @test_throws "isolated" state_from_cases(
            spec, DataFrame(
                id = [1, 2], parent_id = [missing, 1], infection_time = [0.0, 3.0],
                isolation_time = [1.0, missing]
            )
        )

        # A model that draws the infectiousness of each host cannot take infectors.
        heterogeneous = ModelSpec(
            models[:homogeneous]; progression = sir,
            attributes = [transmission_traits(infectiousness = Gamma(2.0, 0.5))]
        )
        @test_throws "infectiousness" state_from_cases(heterogeneous, tree; now = 4.0)
        @test state_from_cases(
            heterogeneous, cases; now = 4.0, rng = StableRNG(1)
        ).cumulative_cases == 3

        # Onset and isolation are fixed on the seeded hosts.
        timed = DataFrame(
            id = [12, 31], infection_time = [0.0, 1.0], onset_time = [2.0, missing],
            isolation_time = [3.0, missing]
        )
        incubating = ModelSpec(
            models[:homogeneous]; progression = sir,
            attributes = [clinical_presentation(incubation_period = Exponential(5.0))]
        )
        for seed in 1:20
            state = state_from_cases(incubating, timed; now = 4.0, rng = StableRNG(seed))
            @test state.individuals[12].state[:onset_time] == 2.0
            @test !is_asymptomatic(state.individuals[12])
            # A host listed without an onset had none by `now`.
            onset = get(state.individuals[31].state, :onset_time, NaN)
            @test isnan(onset) || onset > 4.0
        end

        # A host isolated at t infects no one after t.
        fast = ModelSpec(
            HomogeneousProcess(; transmission_rate = 2.0, population_size = 60);
            progression = sir
        )
        seed_host = DataFrame(id = [1], infection_time = [0.0], isolation_time = [0.5])
        for seed in 1:10
            later = simulate(
                fast, state_from_cases(fast, seed_host; now = 0.5, rng = StableRNG(seed));
                max_time = 20.0, rng = StableRNG(seed)
            )
            @test all(
                i -> !get(i.state, :infected, false) || i.id == 1,
                individuals(later)
            )
        end
    end

    @testset "invalid tables are refused" begin
        spec = ModelSpec(models[:homogeneous]; progression = sir)
        @test_throws ArgumentError state_from_cases(spec, DataFrame(infection_time = [0.0]))
        @test_throws ArgumentError state_from_cases(spec, DataFrame(id = [41], infection_time = [0.0]))
        @test_throws ArgumentError state_from_cases(spec, DataFrame(id = [1, 1], infection_time = [0.0, 1.0]))
        @test_throws ArgumentError state_from_cases(
            spec, DataFrame(id = [1], infection_time = [0.0], type = [1])
        )
        @test_throws ArgumentError state_from_cases(spec, cases; now = 1.0)
        @test_throws ArgumentError state_from_cases(
            ModelSpec(models[:homogeneous]; progression = sir),
            DataFrame(id = ["a"], infection_time = [0.0])
        )
    end
end
