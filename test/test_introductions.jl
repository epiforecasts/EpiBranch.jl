using Distributions
using DataFrames
using StableRNGs

@testset "BranchingProcess introduced cases" begin
    times = [3.0, 10.0, 25.0]

    @testset "Imports start at their own times, as external seeds" begin
        # Offspring of zero: only the index case and the imports are infected.
        model = BranchingProcess(Poisson(0.0), Exponential(5.0); introductions = IntroducedCases(times = times))
        state = simulate(model; rng = StableRNG(1))
        inds = individuals(state)
        @test length(inds) == 4
        @test [i.infection_time for i in inds] == [0.0, times...]
        @test all(i -> i.state[:index], inds)
        @test [get(i.state, :infection_route, nothing) for i in inds] ==
            [nothing, :arrival, :arrival, :arrival]
        @test state.cumulative_cases == 4
    end

    @testset "Imports add to n_initial" begin
        model = BranchingProcess(Poisson(0.0), Exponential(5.0); introductions = IntroducedCases(times = times))
        state = simulate(model; n_initial = 2, rng = StableRNG(1))
        @test [i.infection_time for i in individuals(state)] == [0.0, 0.0, times...]
    end

    @testset "Offspring of an import come after it" begin
        model = BranchingProcess(Poisson(2.0), Exponential(5.0); introductions = IntroducedCases(times = [50.0]))
        state = simulate(model; max_cases = 200, rng = StableRNG(2))
        imported = filter(i -> get(i.state, :infection_route, nothing) === :arrival, individuals(state))
        @test length(imported) == 1
        @test all(i -> i.infection_time >= 50.0, individuals(state)[imported[1].secondary_case_ids])
    end

    @testset "Imports share capacity limits and the population" begin
        # Only the import has offspring. It arrives after the index case has
        # used up a population of two, so none of its offspring can be infected.
        model = BranchingProcess(
            (rng, ind) -> ind.infection_time > 0 ? 10 : 0, Exponential(5.0);
            introductions = IntroducedCases(times = [1.0]), population_size = 2
        )
        state = simulate(model; rng = StableRNG(3))
        @test state.cumulative_cases == 2
        capped = simulate(
            BranchingProcess(Poisson(0.0), Exponential(5.0); introductions = IntroducedCases(times = times));
            max_cases = 2, rng = StableRNG(3)
        )
        @test capped.cumulative_cases == 2
    end

    @testset "An import after max_time stays uninfected" begin
        model = BranchingProcess(Poisson(0.0), Exponential(5.0); introductions = IntroducedCases(times = times))
        state = simulate(model; max_time = 12.0, rng = StableRNG(4))
        @test count(is_infected, individuals(state)) == 3
    end

    @testset "Invalid introductions are refused" begin
        @test_throws ArgumentError IntroducedCases(times = [-1.0])
        @test_throws ArgumentError IntroducedCases(times = [1.0], rate = 0.1)
        @test_throws ArgumentError IntroducedCases()
        @test_throws ArgumentError BranchingProcess(Poisson(1.0); introductions = 0.5)
        @test_throws ArgumentError BranchingProcess(Poisson(1.0); introductions = "daily")
        @test_throws "no susceptibles" BranchingProcess(
            Poisson(1.0); introductions = IntroductionHazard(rate = 0.1, until = 5.0)
        )
    end

    @testset "Imports in a multi-type model draw their type uniformly" begin
        model = BranchingProcess(
            (rng, ind) -> zeros(Int, 2), Exponential(5.0);
            n_types = 2, introductions = IntroducedCases(times = fill(1.0, 200))
        )
        state = simulate(model; index_types = [1], rng = StableRNG(5))
        inds = individuals(state)
        @test individual_type(inds[1]) == 1
        n2 = count(i -> individual_type(i) == 2, inds[2:end])
        @test 60 < n2 < 140
    end
end

@testset "BranchingProcess introduced cases at a rate" begin
    quiet(imp) = BranchingProcess(Poisson(0.0), Exponential(5.0); introductions = IntroducedCases(rate = imp))
    imported(state) = [i.infection_time for i in individuals(state)[2:end]]

    @testset "A constant rate gives Poisson arrivals within max_time" begin
        counts = [
            length(imported(simulate(quiet(0.5); max_time = 40.0, rng = StableRNG(s))))
                for s in 1:300
        ]
        @test isapprox(sum(counts) / 300, 20.0; atol = 0.7)
        state = simulate(quiet(0.5); max_time = 40.0, rng = StableRNG(1))
        @test all(i -> get(i.state, :infection_route, nothing) === :arrival, individuals(state)[2:end])
        @test all(<(40.0), imported(state))
    end

    @testset "A schedule or function of time sets the rate on each day" begin
        steps = Steps([10.0], [0.0, 2.0])
        times = reduce(
            vcat,
            [imported(simulate(quiet(steps); max_time = 20.0, rng = StableRNG(s))) for s in 1:100]
        )
        @test all(>=(10.0), times)
        @test isapprox(length(times) / 100, 20.0; atol = 1.5)
        fn = t -> t < 10 ? 0.0 : 2.0
        ftimes = reduce(
            vcat,
            [imported(simulate(quiet(fn); max_time = 20.0, rng = StableRNG(s))) for s in 1:100]
        )
        @test all(>=(10.0), ftimes)
        @test isapprox(length(ftimes) / 100, 20.0; atol = 1.5)
        seasonal = Seasonal(amplitude = 1.0, peak_day = 0.0, period = 20.0)
        scaled = t -> 3 * EpiBranch.calendar_multiplier(seasonal, t)
        stimes = reduce(
            vcat,
            [imported(simulate(quiet(scaled); max_time = 20.0, rng = StableRNG(s))) for s in 1:200]
        )
        # The mean rate is three a day. Few arrive near the trough on day 10.
        @test isapprox(length(stimes) / 200, 60.0; atol = 3.0)
        @test count(t -> 8 < t < 12, stimes) < count(t -> t < 2 || t > 18, stimes) / 2
    end

    @testset "Rate-based imports share capacity limits" begin
        state = simulate(quiet(5.0); max_cases = 10, max_time = 100.0, rng = StableRNG(2))
        @test state.cumulative_cases == 10
    end

    @testset "A rate needs max_time, and invalid rates are refused" begin
        @test_throws ArgumentError simulate(quiet(0.5); rng = StableRNG(1))
        @test_throws ArgumentError quiet(-1.0)
        @test_throws ArgumentError quiet("daily")
        # `until` supplies the end a rate needs, and bounds the arrivals.
        bounded = BranchingProcess(
            Poisson(0.0), Exponential(5.0);
            introductions = IntroducedCases(rate = 1.0, until = 10.0)
        )
        arrivals = [i.infection_time for i in individuals(simulate(bounded; rng = StableRNG(1)))[2:end]]
        @test !isempty(arrivals) && all(<(10.0), arrivals)
    end

    @testset "A function rate above its grid bound is refused, not under-drawn" begin
        pulse = t -> 50.02 <= t < 50.08 ? 50.0 : 1.0
        threw = [
            try
                simulate(quiet(pulse); max_time = 100.0, rng = StableRNG(s))
                false
            catch e
                e isa ArgumentError
            end
                for s in 1:300
        ]
        @test any(threw)
    end
end

@testset "A count-eligible model with introduced cases runs as individuals" begin
    gt = DiscreteNonParametric([1.0, 2.0], [0.5, 0.5])
    plain = BranchingProcess(Poisson(0.0), gt)
    @test EpiBranch.count_rule(plain) !== nothing
    model = BranchingProcess(Poisson(0.0), gt; introductions = IntroducedCases(times = [7.0]))
    @test EpiBranch.count_rule(model) === nothing
    state = simulate(model; max_time = 20.0, rng = StableRNG(6))
    @test [i.infection_time for i in individuals(state)] == [0.0, 7.0]
end

@testset "Starting from observed cases refuses introduced cases" begin
    cases = DataFrame(
        id = [1, 2], parent_id = [missing, 1], infection_time = [0.0, 2.0]
    )
    obs_model = BranchingProcess(Poisson(1.0), Gamma(2.0, 2.0); introductions = IntroducedCases(times = [7.0]))
    @test_throws ArgumentError state_from_cases(obs_model, cases; rng = StableRNG(7))
end

@testset "Introductions on a fixed population" begin
    sir = [Transition(:recovered; from = :infection, rate = 0.2, terminal = true)]
    # No transmission within the population, so who is infected, and when, is
    # decided by the introductions alone.
    still = Exponential(1.0e9)
    models = Dict(
        :homogeneous => intro -> HomogeneousProcess(;
            transmission_rate = 0.0, population_size = 60, introductions = intro
        ),
        :mixing => intro -> MixingProcess(;
            population_size = 60, rate = (a, b) -> 0.0, introductions = intro
        ),
        :network => intro -> NetworkProcess(
            [[mod1(i + 1, 60), mod1(i - 1, 60)] for i in 1:60], still; introductions = intro
        ),
        :household => intro -> HouseholdProcess(fill(3, 20), still; introductions = intro),
        :routed => intro -> RoutedNetwork(
            [
                RouteWindow(
                    :ring; kernel = still,
                    reach = [[mod1(i + 1, 60), mod1(i - 1, 60)] for i in 1:60]
                ),
            ]; introductions = intro
        ),
    )
    infected(state) = filter(i -> get(i.state, :infected, false), individuals(state))

    @testset "$name: introduced cases infect distinct hosts at their arrival times" for (name, build) in models
        spec = ModelSpec(build(IntroducedCases(times = [1.0, 2.5, 4.0])); progression = sir)
        # A household model seeds every household's index case; the others seed one.
        state = simulate(spec; initial_cases = [1], max_time = 10.0, rng = StableRNG(1))
        cases = infected(state)
        external = filter(i -> get(i.state, :infection_route, nothing) === :arrival, cases)
        @test sort([i.infection_time for i in external]) == [1.0, 2.5, 4.0]
        @test allunique(i.id for i in external)
        @test all(i -> i.state[:index], external)
        @test length(cases) == 4
    end

    @testset "$name: introduced cases at a rate are Poisson over until" for (name, build) in models
        spec = ModelSpec(build(IntroducedCases(rate = 0.1, until = 20.0)); progression = sir)
        counts = [
            length(
                filter(
                    i -> get(i.state, :infection_route, nothing) === :arrival,
                    infected(simulate(spec; initial_cases = [1], max_time = 50.0, rng = StableRNG(s)))
                )
            )
                for s in 1:200
        ]
        @test isapprox(sum(counts) / 200, 2.0; atol = 0.4)
        @test_throws ArgumentError simulate(
            ModelSpec(build(IntroducedCases(rate = 0.1)); progression = sir);
            initial_cases = [1], rng = StableRNG(1)
        )
    end

    @testset "an introduction hazard infects each susceptible at its own rate" begin
        spec = ModelSpec(
            models[:homogeneous](IntroductionHazard(rate = 0.01, until = 30.0)); progression = sir
        )
        n = [
            length(infected(simulate(spec; max_time = 100.0, rng = StableRNG(s))))
                for s in 1:200
        ]
        @test isapprox(sum(n) / 200, 60 * (1 - exp(-0.3)); atol = 1.0)
        state = simulate(spec; max_time = 100.0, rng = StableRNG(1))
        @test all(i -> get(i.state, :infection_route, nothing) === :external, infected(state))
        @test all(<=(30.0), [i.infection_time for i in infected(state)])
    end

    @testset "both together, and the forms that are refused" begin
        both = (IntroducedCases(times = [5.0]), IntroductionHazard(rate = 0.01, until = 10.0))
        @test introductions(models[:homogeneous](both)) == both
        @test introductions(models[:homogeneous](nothing)) == ()
        state = simulate(
            ModelSpec(models[:homogeneous](both); progression = sir); max_time = 50.0,
            rng = StableRNG(2)
        )
        @test any(i -> i.infection_time == 5.0, infected(state))
        routes(s) = [(i.infection_time, i.state[:infection_route]) for i in infected(s) if haskey(i.state, :infection_route)]
        @test count(r -> r[2] === :arrival, routes(state)) == 1
        @test only(filter(r -> r[2] === :arrival, routes(state)))[1] == 5.0
        @test all(r -> r[2] in (:arrival, :external), routes(state))
        @test_throws "plain number" models[:homogeneous](0.01)
        @test_throws ArgumentError models[:homogeneous](
            (IntroducedCases(times = [1.0]), IntroducedCases(times = [2.0]))
        )
        @test_throws ArgumentError IntroductionHazard(rate = -0.1)
        @test_throws ArgumentError IntroductionHazard(rate = 0.1, until = -1.0)
        @test_throws ArgumentError simulate(
            ModelSpec(models[:homogeneous](IntroductionHazard(rate = 0.1)); progression = sir);
            rng = StableRNG(1)
        )
        @test_throws DimensionMismatch models[:homogeneous](
            IntroductionHazard(rate = fill(0.01, 5), until = 10.0)
        )
    end
end

@testset "Introduced cases land on hosts still susceptible on their day" begin
    sir = [Transition(:recovered; from = :infection, rate = 0.2, terminal = true)]
    arrivals = collect(0.5:0.5:5.0)
    intro = IntroducedCases(times = arrivals)
    models = Dict(
        :homogeneous => HomogeneousProcess(;
            transmission_rate = 1.0, population_size = 200, introductions = intro
        ),
        :network => NetworkProcess(
            [[mod1(i + 1, 400), mod1(i - 1, 400)] for i in 1:400],
            Exponential(2.0); introductions = intro
        ),
        :household => HouseholdProcess(fill(4, 50), Exponential(0.5); introductions = intro),
    )
    @testset "$name" for (name, model) in models
        for seed in 1:5
            state = simulate(
                ModelSpec(model; progression = sir);
                initial_cases = [1], max_time = 20.0, rng = StableRNG(seed)
            )
            external = filter(
                i -> get(i.state, :infection_route, nothing) === :arrival,
                individuals(state)
            )
            @test sort([i.infection_time for i in external]) == arrivals
        end
    end
end

@testset "Introduced cases do nothing once every host is infected" begin
    sir = [Transition(:recovered; from = :infection, rate = 0.1, terminal = true)]
    model = HomogeneousProcess(;
        transmission_rate = 5.0, population_size = 30,
        introductions = IntroducedCases(times = collect(1.0:0.25:30.0))
    )
    for seed in 1:5
        state = simulate(
            ModelSpec(model; progression = sir);
            initial_cases = [1], max_time = 40.0, rng = StableRNG(seed)
        )
        @test length(individuals(state)) == 30
        @test all(!isnothing(i.infection_time) for i in individuals(state))
    end
end

@testset "initial_cases on a homogeneous process" begin
    sir = [Transition(:recovered; rate = 0.2, terminal = true)]
    spec = ModelSpec(
        HomogeneousProcess(transmission_rate = 0.5, population_size = 100); progression = sir
    )
    state = simulate(spec; initial_cases = [7, 40], rng = StableRNG(1))
    seeds = filter(i -> get(i.state, :index, false), individuals(state))
    @test sort([i.id for i in seeds]) == [7, 40]
    @test all(i -> i.infection_time == 0.0, seeds)
    @test_throws ArgumentError simulate(spec; initial_cases = [101], rng = StableRNG(1))
end

@testset "A calendar on every model and route" begin
    sir = [Transition(:recovered; from = :infection, rate = 0.2, terminal = true)]
    lockdown = Steps([6.0], [1.0, 0.0])
    last_infection(state) = maximum(
        i.infection_time for i in individuals(state) if get(i.state, :infected, false)
    )
    adjacency = [[mod1(i + 1, 80), mod1(i - 1, 80), mod1(i + 7, 80)] for i in 1:80]
    models = Dict(
        :homogeneous => HomogeneousProcess(;
            transmission_rate = 3.0, population_size = 80, calendar = lockdown
        ),
        :mixing => MixingProcess(;
            population_size = 80, rate = (a, b) -> 3.0 / 80, calendar = lockdown
        ),
        :network => NetworkProcess(adjacency, Exponential(0.3); calendar = lockdown),
        :household => HouseholdProcess(fill(4, 20), Exponential(0.3); calendar = lockdown),
        :routed => RoutedNetwork(
            [RouteWindow(:ring; kernel = Exponential(0.3), calendar = lockdown, reach = adjacency)]
        ),
        :branching => BranchingProcess(Poisson(3.0), Exponential(0.5); calendar = lockdown),
    )
    # A multiplier of zero from day 6 ends transmission there, so no infection
    # follows it; without the calendar these runs carry on.
    @testset "$name" for (name, model) in models
        state = simulate(ModelSpec(model; progression = sir); max_time = 40.0, rng = StableRNG(3))
        @test count(i -> get(i.state, :infected, true), individuals(state)) > 5
        @test last_infection(state) <= 6.0
    end

    @testset "a schedule of β is refused, and a per-edge kernel cannot take a calendar" begin
        @test_throws "calendar" HomogeneousProcess(;
            transmission_rate = lockdown, population_size = 10
        )
        @test_throws ArgumentError NetworkProcess(
            [[2], [1]], [[Exponential(1.0)], [Exponential(1.0)]]; calendar = lockdown
        )
        @test_throws ArgumentError NetworkProcess(
            [[2], [1]], PairKernel(ctx -> Exponential(1.0); calendar = lockdown);
            calendar = lockdown
        )
    end

    @testset "the calendar scales the rate as a schedule of β did" begin
        # A multiplier of 0.5 halves the rate of every contact: the mean time to
        # a contact on a one-edge network doubles.
        half = NetworkProcess(
            [[2], [1]], HazardKernel(t -> 1.0; upper = 1.0e4); calendar = t -> 0.5
        )
        spec = ModelSpec(half; progression = [Transition(:recovered; delay = 1.0e6, terminal = true)])
        times = [
            individuals(simulate(spec; initial_cases = [1], rng = StableRNG(s)))[2].infection_time
                for s in 1:2000
        ]
        @test isapprox(sum(times) / 2000, 2.0; rtol = 0.1)
    end
end

@testset "Removed introduction keywords name their replacement" begin
    kernel = Exponential(3.0)
    adjacency = [[2], [1, 3], [2]]
    window = RouteWindow(:community; kernel, reach = adjacency)
    builders = Dict(
        "BranchingProcess" => kw -> BranchingProcess(Poisson(0.8), Gamma(2.0, 2.0); kw...),
        "BranchingProcess (no interval)" => kw -> BranchingProcess(Poisson(0.8); kw...),
        "NetworkProcess" => kw -> NetworkProcess(adjacency, kernel; kw...),
        "HouseholdProcess" => kw -> HouseholdProcess(fill(4, 5), kernel; kw...),
        "RoutedNetwork" => kw -> RoutedNetwork([window]; kw...),
    )
    arrivals = ("IntroducedCases", IntroducedCases(rate = 0.1, until = 20.0))
    hazard = ("IntroductionHazard", IntroductionHazard(rate = 0.1, until = 20.0))
    for (name, build) in builders, key in (:importations, :external_hazard, :community_end)
        target, replacement = key === :importations || startswith(name, "BranchingProcess") ?
            arrivals : hazard
        err = try
            build((; key => 1.0)); nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin(string(key), err.msg)
        @test occursin(target, err.msg)
        @test build((; introductions = replacement)) isa TransmissionModel
    end
    @test_throws ArgumentError BranchingProcess(Poisson(0.8); nonsense = 1)
end

@testset "An IntroductionHazard rate can read the person" begin
    spec(rate) = ModelSpec(
        HomogeneousProcess(;
            transmission_rate = 0.0, population_size = 40,
            introductions = IntroductionHazard(; rate, until = 5.0)
        );
        attributes = groups(2),
        progression = [Transition(:recovered; from = :infection, delay = 1.0, terminal = true)]
    )
    by_person(j, person) = person.state[:group] == 1 ? 0.0 : 1000.0
    for s in 1:3
        state = simulate(spec(by_person); max_time = 5.0, rng = StableRNG(s))
        inds = individuals(state)
        infected = filter(i -> get(i.state, :infected, false), inds)
        @test !isempty(infected)
        @test all(i -> i.state[:group] == 2, infected)
        @test all(i -> get(i.state, :infection_route, nothing) === :external, infected)
    end

    # A rate that takes only the number is unchanged.
    state = simulate(spec(j -> j <= 20 ? 0.0 : 1000.0); max_time = 5.0, rng = StableRNG(1))
    @test all(i -> i.id > 20, filter(i -> get(i.state, :infected, false), individuals(state)))

    # A rate that needs a person gets none from the law of a number alone.
    @test_throws ArgumentError EpiBranch.community_introduction_law(by_person, 1)
end

@testset "Finite population on the individual path" begin
    gt = Exponential(4.0)
    model = BranchingProcess(Poisson(1.5), gt; population = Population(5))
    @test_throws ArgumentError simulate(model; n_initial = 8, rng = StableRNG(1))
    @test_throws ArgumentError simulate(
        BranchingProcess(Poisson(1.5), gt; population = Population(5; immune = 5));
        rng = StableRNG(1)
    )
    grouped = BranchingProcess(
        [1.0 0.0; 0.0 1.0], R -> Poisson(R), gt; population = Population([5, 2])
    )
    @test_throws ArgumentError simulate(grouped; index_types = [2, 2, 2], rng = StableRNG(1))
    @test simulate(grouped; index_types = [2, 2], rng = StableRNG(1)) isa EpiBranch.SimulationState

    arrivals = BranchingProcess(
        Poisson(0.0), gt; population = Population(5),
        introductions = IntroducedCases(times = collect(1.0:10.0))
    )
    for seed in 1:20
        state = simulate(arrivals; n_initial = 2, rng = StableRNG(seed))
        @test state.cumulative_cases == 5
        @test count(is_infected, individuals(state)) == 5
    end

    grouped_arrivals = BranchingProcess(
        [0.0 0.0; 0.0 0.0], R -> Poisson(R), gt; population = Population([5, 2]),
        introductions = IntroducedCases(times = collect(1.0:20.0))
    )
    for seed in 1:20
        state = simulate(grouped_arrivals; index_types = [1], rng = StableRNG(seed))
        types = [EpiBranch.individual_type(i) for i in individuals(state) if is_infected(i)]
        @test count(==(1), types) <= 5
        @test count(==(2), types) <= 2
    end

    thinned = BranchingProcess(
        Poisson(3.0), gt; population = Population(30),
        introductions = IntroducedCases(times = collect(1.0:40.0))
    )
    for seed in 1:20
        state = simulate(thinned; rng = StableRNG(seed))
        @test count(is_infected, individuals(state)) <= 30
    end
end

@testset "A person-reading IntroductionHazard rate in the likelihoods" begin
    by_person(j, person) = person.state[:group] == 1 ? 0.02 : 0.08
    sir = [
        Transition(:infectious; from = :infection, delay = 1.0),
        Transition(:recovered; from = :infectious, delay = 4.0, terminal = true),
    ]
    by_group(group) = [g == 1 ? 0.02 : 0.08 for g in group]

    @testset "household" begin
        model(rate) = ModelSpec(
            HouseholdProcess(
                fill(4, 60), Exponential(3.0);
                introductions = IntroductionHazard(; rate, until = 30.0)
            );
            attributes = groups(2), progression = sir
        )
        data = infections(
            simulate(model(by_person); rng = StableRNG(3)), model(by_person);
            host_times = (:group,)
        )
        group = data.host_times.group
        @test length(unique(group)) == 2
        expected = loglikelihood(data, model(by_group(group)))
        @test isfinite(expected)
        @test loglikelihood(data, model(by_person)) ≈ expected

        # A rate with different values for the two groups changes the likelihood.
        other(j, person) = person.state[:group] == 1 ? 0.2 : 0.08
        @test loglikelihood(data, model(other)) != expected

        # Without the attribute recorded, the rate cannot read it.
        bare = infections(simulate(model(by_person); rng = StableRNG(3)), model(by_person))
        @test_throws Exception loglikelihood(bare, model(by_person))
    end

    @testset "network" begin
        n = 30
        adj = [[mod1(i + 1, n), mod1(i - 1, n)] for i in 1:n]
        model(rate) = ModelSpec(
            NetworkProcess(adj, Exponential(3.0); introductions = IntroductionHazard(; rate, until = 30.0));
            attributes = groups(2), progression = sir
        )
        data = infections(
            simulate(model(by_person); rng = StableRNG(4)), model(by_person);
            host_times = (:group,)
        )
        expected = loglikelihood(data, model(by_group(data.host_times.group)))
        @test isfinite(expected)
        @test loglikelihood(data, model(by_person)) ≈ expected
    end

    @testset "final statuses" begin
        process(rate) = HouseholdProcess(
            fill(2, 6), Exponential(3.0);
            introductions = IntroductionHazard(; rate, until = 30.0)
        )
        group = repeat([1, 2], 6)
        status = [true, false, false, true, true, true, false, false, true, false, false, true]
        data = HouseholdFinalStatuses(status; host_times = (; group))
        expected = loglikelihood(
            HouseholdFinalStatuses(status), process(by_group(group)); window = 4.0
        )
        @test loglikelihood(data, process(by_person); window = 4.0) ≈ expected
        @test_throws ArgumentError HouseholdFinalStatuses(status; host_times = (; group = [1, 2]))
    end
end

@testset "Continuing a paused run keeps the arrivals still due" begin
    sir = [Transition(:recovered; from = :infection, rate = 0.2, terminal = true)]
    arrival_days(s) = sort(
        [
            i.infection_time for i in individuals(s)
                if get(i.state, :infection_route, nothing) === :arrival
        ]
    )
    arrival_times = [1.0, 5.0, 20.0, 25.0]
    intro = IntroducedCases(times = arrival_times)
    models = Dict(
        :branching => BranchingProcess(Poisson(0.0), Exponential(1.0); introductions = intro),
        :homogeneous => ModelSpec(
            HomogeneousProcess(;
                transmission_rate = 0.0, population_size = 50, introductions = intro
            ); progression = sir
        ),
        :household => ModelSpec(
            HouseholdProcess(fill(4, 20), Exponential(0.5); introductions = intro);
            progression = sir
        ),
    )
    @testset "$name" for (name, model) in models
        kwargs = name === :branching ? (; n_initial = 1) : (; initial_cases = [1])
        straight = simulate(model; kwargs..., max_time = 30.0, rng = StableRNG(1))
        paused = simulate(model; kwargs..., max_time = 10.0, rng = StableRNG(1))
        @test !paused.extinct
        @test arrival_days(paused) == [1.0, 5.0]
        simulate(model, paused; max_time = 30.0)
        @test arrival_days(paused) == arrival_days(straight) == arrival_times
        @test paused.cumulative_cases == straight.cumulative_cases
        # Several pauses, one of them before any arrival.
        steps = simulate(model; kwargs..., max_time = 0.5, rng = StableRNG(1))
        for t in (3.0, 10.0, 22.0, 30.0)
            simulate(model, steps; max_time = t)
        end
        @test arrival_days(steps) == arrival_times
    end

    @testset "A state with nothing due is extinct" begin
        model = BranchingProcess(
            Poisson(0.0), Exponential(1.0); introductions = IntroducedCases(times = [1.0, 5.0])
        )
        @test simulate(model; max_time = 10.0, rng = StableRNG(1)).extinct
        until = BranchingProcess(
            Poisson(0.0), Exponential(1.0);
            introductions = IntroducedCases(rate = 0.5, until = 10.0)
        )
        @test simulate(until; max_time = 10.0, rng = StableRNG(1)).extinct
        past = BranchingProcess(
            Poisson(0.0), Exponential(1.0);
            introductions = IntroducedCases(times = [25.0], until = 20.0)
        )
        @test simulate(past; max_time = 10.0, rng = StableRNG(1)).extinct
    end

    @testset "A rate continues at the same rate after the pause" begin
        model = BranchingProcess(
            Poisson(0.0), Exponential(1.0); introductions = IntroducedCases(rate = 0.5)
        )
        n = 2000
        straight = mean(
            simulate(model; max_time = 30.0, rng = StableRNG(i)).cumulative_cases
                for i in 1:n
        )
        continued = mean(
            begin
                s = simulate(model; max_time = 10.0, rng = StableRNG(i))
                simulate(model, s; max_time = 30.0).cumulative_cases
            end for i in 1:n
        )
        @test straight ≈ 16.0 atol = 0.5
        @test continued ≈ straight atol = 0.5
    end
end
