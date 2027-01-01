# Tests for transmission beside the contacts of a NetworkProcess: `mixing`,
# the contact interval between people who are not listed contacts, and
# `BackgroundHazard`, a hazard with no source.

using Test
using EpiBranch
using Distributions
using StableRNGs

# Two towns of `n` people in households of five, contacts wired inside a town only.
function _two_towns(n; extra = 3n ÷ 2, rng = StableRNG(1))
    N = 2n
    adjacency = [
        [j for j in (5 * ((i - 1) ÷ 5) + 1):(5 * ((i - 1) ÷ 5) + 5) if j != i] for i in 1:N
    ]
    for town in (1:n, (n + 1):N), _ in 1:extra
        i, j = rand(rng, town, 2)
        (i == j || j in adjacency[i]) && continue
        push!(adjacency[i], j)
        push!(adjacency[j], i)
    end
    return adjacency
end

const _MIXING_PROGRESSION = [
    Transition(:recovered; from = :infection, delay = Gamma(3.0, 2.0), terminal = true),
]

_in_town_2(state, n) = count(i -> is_infected(i) && i.id > n, individuals(state))
_routes(state) = filter(!ismissing, linelist(state).infection_route)

@testset "NetworkProcess mixing" begin
    n = 200
    adjacency = _two_towns(n)
    town(id) = id <= n ? 1 : 2
    plain = ModelSpec(
        NetworkProcess(adjacency, Exponential(10.0)); progression = _MIXING_PROGRESSION
    )
    # Almost no mixing inside a town and a little between the towns.
    cross = PairKernel(
        ctx -> Exponential(town(ctx.infector) == town(ctx.susceptible) ? 1.0e9 : 1.0e4)
    )
    mixed = ModelSpec(
        NetworkProcess(adjacency, Exponential(10.0); mixing = cross);
        progression = _MIXING_PROGRESSION
    )

    @testset "infection crosses between unlinked towns, recorded as mixing" begin
        without = simulate(plain; initial_cases = [1], max_time = 30.0, rng = StableRNG(2))
        @test _in_town_2(without, n) == 0
        state = simulate(mixed; initial_cases = [1], max_time = 30.0, rng = StableRNG(2))
        @test _in_town_2(state, n) > 0
        routes = _routes(state)
        @test Set(routes) == Set(["network", "mixing"])
        crossed = [
            i for i in individuals(state)
                if is_infected(i) && get(i.state, :infection_route, nothing) === :mixing
        ]
        @test !isempty(crossed)
        # Every infection through mixing is between people who are not listed contacts.
        @test all(i -> !(i.id in adjacency[i.parent_id]), crossed)
    end

    @testset "a function of the pair and a single distribution are also accepted" begin
        by_function = ModelSpec(
            NetworkProcess(
                adjacency, Exponential(10.0);
                mixing = (i, j) -> Exponential(town(i) == town(j) ? 1.0e9 : 1.0e4)
            ); progression = _MIXING_PROGRESSION
        )
        state = simulate(by_function; initial_cases = [1], max_time = 30.0, rng = StableRNG(2))
        @test _in_town_2(state, n) > 0
        everywhere = ModelSpec(
            NetworkProcess(adjacency, Exponential(10.0); mixing = Exponential(1.0e4));
            progression = _MIXING_PROGRESSION
        )
        state = simulate(everywhere; initial_cases = [1], max_time = 30.0, rng = StableRNG(2))
        @test _in_town_2(state, n) > 0
    end

    @testset "mixing reads the attributes and the day of both people" begin
        ages = [isodd(i) ? 20 : 70 for i in 1:(2n)]
        aged = PairKernel(
            (ctx, source, target) -> Exponential(target.age == 70 ? 1.0e9 : 1.0e4);
            state = ind -> (age = ages[ind.id],), watches = ()
        )
        model = ModelSpec(
            NetworkProcess(adjacency, Exponential(10.0); mixing = aged);
            progression = _MIXING_PROGRESSION
        )
        state = simulate(model; initial_cases = [1], max_time = 30.0, rng = StableRNG(3))
        by_mixing = [
            i.id for i in individuals(state)
                if is_infected(i) && get(i.state, :infection_route, nothing) === :mixing
        ]
        @test !isempty(by_mixing)
        @test all(isodd, by_mixing)

        closed = PairKernel(
            ctx -> Exponential(2.0e3); calendar = Steps([5.0], [1.0, 0.0])
        )
        late = ModelSpec(
            NetworkProcess(adjacency, Exponential(10.0); mixing = closed);
            progression = _MIXING_PROGRESSION
        )
        times = Float64[]
        for seed in 1:3
            state = simulate(late; initial_cases = [1, 2, 3], max_time = 30.0, rng = StableRNG(seed))
            append!(
                times, [
                    i.infection_time for i in individuals(state)
                        if is_infected(i) && get(i.state, :infection_route, nothing) === :mixing
                ]
            )
        end
        @test !isempty(times)
        @test all(<(5.0), times)
    end

    @testset "contact tracing reaches listed contacts only" begin
        households = _two_towns(n; extra = 0)
        clinical = clinical_presentation(
            incubation_period = LogNormal(0.0, 0.3), prob_asymptomatic = 0.0
        )
        ivs = [
            Isolation(delay = Exponential(0.5), duration = Inf),
            ContactTracing(probability = 1.0, delay = Exponential(0.2), action = FlagOnly()),
        ]
        traced_model = ModelSpec(
            NetworkProcess(households, Exponential(4.0); mixing = Exponential(1.0e3));
            progression = _MIXING_PROGRESSION, interventions = ivs, attributes = clinical
        )
        mixing_cases = 0
        traced_cases = 0
        for seed in 1:8
            state = simulate(
                traced_model; initial_cases = [1], max_time = 25.0, rng = StableRNG(seed)
            )
            infected = [i.id for i in individuals(state) if is_infected(i)]
            listed = Set(reduce(vcat, (households[i] for i in infected)))
            traced = [i.id for i in individuals(state) if is_traced(i)]
            @test issubset(traced, listed)
            traced_cases += length(traced)
            mixing_cases += count(
                i -> get(i.state, :infection_route, nothing) === :mixing, individuals(state)
            )
        end
        @test mixing_cases > 0
        @test traced_cases > 0
    end

    @testset "a continued run agrees with one run straight through" begin
        straight = simulate(mixed; initial_cases = [1], max_time = 30.0, rng = StableRNG(5))
        paused = simulate(mixed; initial_cases = [1], max_time = 12.0, rng = StableRNG(5))
        simulate(mixed, paused; max_time = 30.0)
        times(s) = [i.infection_time for i in individuals(s) if is_infected(i)]
        @test times(paused) == times(straight)
    end

    @testset "a mixing kernel per contact is refused" begin
        @test_throws ArgumentError NetworkProcess(
            adjacency, Exponential(10.0); mixing = [Exponential.(ones(length(a))) for a in adjacency]
        )
        @test_throws ArgumentError NetworkProcess(
            adjacency, Exponential(10.0); background = 1.0
        )
    end

    @testset "continue_with_infections! reaches a person at risk only through mixing" begin
        faint = ModelSpec(
            NetworkProcess(
                adjacency, Exponential(10.0);
                mixing = PairKernel(ctx -> Exponential(town(ctx.infector) == town(ctx.susceptible) ? 1.0e9 : 1.0e8))
            ); progression = _MIXING_PROGRESSION
        )
        state = simulate(faint; initial_cases = [1, 101], max_time = 20.0, rng = StableRNG(6))
        @test _in_town_2(state, n) == 0
        result = continue_with_infections!(
            faint, state, Dict(2 => 1, 1 => 1); max_time = 21.0, group = p -> town(p.id)
        )
        @test _in_town_2(state, n) == 1
        @test result.hazard[2] > 0
        added = [
            i for i in individuals(state)
                if is_infected(i) && i.infection_time > 20.0
        ]
        @test length(added) == 2
        @test any(i -> i.id > n && i.state[:infection_route] === :mixing, added)
        # The hazard of group 2 is the summed mixing hazard of the infectious people.
        @test result.at_risk[2] == n
        # Without mixing the same request cannot be placed.
        bare = simulate(plain; initial_cases = [1, 101], max_time = 20.0, rng = StableRNG(6))
        @test_throws ArgumentError continue_with_infections!(
            plain, bare, Dict(2 => 1); max_time = 21.0, group = p -> town(p.id)
        )
    end

    @testset "given infections can name an infector outside the listed contacts" begin
        state = simulate(mixed; initial_cases = [1], max_time = 3.0, rng = StableRNG(7))
        infected = findfirst(i -> i.id == 1, individuals(state))
        target = n + 7
        continue_with_infections!(
            mixed, state, [(id = target, time = 3.5, infector = 1)]; max_time = 4.0
        )
        person = individuals(state)[target]
        @test is_infected(person)
        @test person.parent_id == 1
        @test person.state[:infection_route] === :mixing
    end
end

@testset "NetworkProcess mixing likelihood" begin
    n = 40
    adjacency = _two_towns(n; extra = 40, rng = StableRNG(11))
    N = 2n
    progression = [Transition(:recovered; from = :infection, delay = 4.0, terminal = true)]
    mixing = Exponential(60.0)
    mixed = ModelSpec(
        NetworkProcess(adjacency, Exponential(8.0); mixing); progression
    )
    # The same model with every pair listed: mixing is the network's kernel off the lists.
    complete = [setdiff(1:N, [i]) for i in 1:N]
    # A listed pair has the listed kernel, so give the listed contacts a kernel of their own.
    listed = Set((i, j) for i in 1:N for j in adjacency[i])
    kernel = (i, j) -> (i, j) in listed ? Exponential(8.0) : mixing
    reference = ModelSpec(NetworkProcess(complete, kernel); progression)

    @testset "matches the same model with every pair listed" begin
        for seed in 1:3
            state = simulate(mixed; n_initial = 2, max_time = 25.0, rng = StableRNG(seed))
            data = infections(state, mixed)
            @test data isa RoutedInfections
            ll = loglikelihood(data, mixed)
            @test isfinite(ll)
            @test ll ≈ loglikelihood(infections(state, reference), reference)
            @test ll ≈ loglikelihood(data, mixed.process)
        end
    end

    @testset "the likelihood falls as mixing is mistaken for something else" begin
        state = simulate(mixed; n_initial = 2, max_time = 25.0, rng = StableRNG(1))
        data = infections(state, mixed)
        near = ModelSpec(NetworkProcess(adjacency, Exponential(8.0); mixing = Exponential(60.0)); progression)
        far = ModelSpec(NetworkProcess(adjacency, Exponential(8.0); mixing = Exponential(1.0e7)); progression)
        @test loglikelihood(data, near) > loglikelihood(data, far)
    end

    @testset "data read without the second route is refused" begin
        plain = NetworkProcess(adjacency, Exponential(8.0))
        @test_throws ArgumentError loglikelihood(
            NetworkInfections(adjacency, fill(NaN, N), fill(NaN, N), fill(Inf, N), falses(N)),
            mixed.process
        )
        @test_throws ArgumentError loglikelihood(
            infections(simulate(mixed; n_initial = 2, max_time = 5.0, rng = StableRNG(1)), mixed),
            plain
        )
    end
end

@testset "BackgroundHazard" begin
    n = 100
    adjacency = _two_towns(n; extra = 100, rng = StableRNG(12))
    town(id) = id <= n ? 1 : 2
    counts(state, day) = Dict(
        g => count(p -> is_infected(p) && town(p.id) == g, individuals(state)) for g in 1:2
    )

    @testset "a rate that reads the run so far" begin
        # Each earlier infection in a town raises everyone's rate there, and nobody is
        # at risk in a town with none.
        hazard = BackgroundHazard(
            (person, day, c) -> 0.002 * c[town(person.id)]; summary = counts
        )
        model = ModelSpec(
            NetworkProcess(adjacency, Exponential(1.0e6); background = hazard);
            progression = _MIXING_PROGRESSION
        )
        state = simulate(model; initial_cases = [1], max_time = 30.0, rng = StableRNG(1))
        infected = [i for i in individuals(state) if is_infected(i)]
        @test length(infected) > 5
        @test all(i -> i.id <= n, infected)
        @test Set(_routes(state)) == Set(["background"])
        @test all(i -> i.state[:infection_route] === :background, filter(i -> i.id != 1, infected))
    end

    @testset "a finite time limit is needed" begin
        hazard = BackgroundHazard((person, day, _) -> 0.01)
        model = ModelSpec(
            NetworkProcess(adjacency, Exponential(10.0); background = hazard);
            progression = _MIXING_PROGRESSION
        )
        @test_throws ArgumentError simulate(model; initial_cases = [1])
    end

    @testset "a constant rate gives the expected number of infections" begin
        rate = 0.01
        hazard = BackgroundHazard((person, day, _) -> rate)
        model = ModelSpec(
            NetworkProcess(adjacency, Exponential(1.0e9); background = hazard);
            progression = _MIXING_PROGRESSION
        )
        runs = [
            count(is_infected, individuals(simulate(model; n_initial = 1, max_time = 20.0, rng = StableRNG(s))))
                for s in 1:40
        ]
        expected = 1 + (2n - 1) * (1 - exp(-rate * 20.0))
        @test isapprox(sum(runs) / length(runs), expected; atol = 1.0)
    end

    @testset "a continued run agrees with one run straight through" begin
        hazard = BackgroundHazard((person, day, c) -> 0.001 * c[town(person.id)] + 1.0e-4; summary = counts)
        model = ModelSpec(
            NetworkProcess(adjacency, Exponential(10.0); background = hazard);
            progression = _MIXING_PROGRESSION
        )
        straight = simulate(model; initial_cases = [1], max_time = 25.0, rng = StableRNG(3))
        paused = simulate(model; initial_cases = [1], max_time = 9.5, rng = StableRNG(3))
        simulate(model, paused; max_time = 25.0)
        infected_times(s) = [i.infection_time for i in individuals(s) if is_infected(i)]
        @test infected_times(paused) == infected_times(straight)
    end

    @testset "a vaccinated person is protected from it" begin
        hazard = BackgroundHazard((person, day, _) -> 0.05)
        vaccine = MassVaccination(leaky_efficacy = 1.0, eligibility_time = -100.0, coverage = 1.0)
        model = ModelSpec(
            NetworkProcess(adjacency, Exponential(1.0e9); background = hazard);
            progression = _MIXING_PROGRESSION, interventions = [vaccine]
        )
        state = simulate(model; initial_cases = [1], max_time = 20.0, rng = StableRNG(2))
        @test count(is_infected, individuals(state)) == 1
    end

    @testset "the likelihood refuses it" begin
        hazard = BackgroundHazard((person, day, _) -> 0.01)
        model = ModelSpec(
            NetworkProcess(adjacency, Exponential(10.0); background = hazard);
            progression = _MIXING_PROGRESSION
        )
        state = simulate(model; initial_cases = [1], max_time = 10.0, rng = StableRNG(1))
        @test_throws ArgumentError loglikelihood(infections(state, model), model)
    end

    @testset "continue_with_infections! reaches a person at risk only through it" begin
        hazard = BackgroundHazard(
            (person, day, c) -> 0.0002 + 0.0005 * c[town(person.id)]; summary = counts
        )
        model = ModelSpec(
            NetworkProcess(adjacency, Exponential(1.0e9); background = hazard);
            progression = _MIXING_PROGRESSION
        )
        state = simulate(model; initial_cases = [1], max_time = 15.0, rng = StableRNG(8))
        before = count(i -> is_infected(i) && i.id > n, individuals(state))
        result = continue_with_infections!(
            model, state, Dict(2 => 2, 1 => 1); max_time = 16.0, group = p -> town(p.id)
        )
        @test count(i -> is_infected(i) && i.id > n, individuals(state)) == before + 2
        @test result.hazard[2] > 0
        @test result.level[2] ≈ 2 / result.hazard[2]
        added = [i for i in individuals(state) if is_infected(i) && i.infection_time > 15.0]
        @test length(added) == 3
        @test count(i -> get(i.state, :infection_route, nothing) === :background, added) >= 2
        # The paused run goes on afterwards.
        simulate(model, state; max_time = 20.0)
        @test count(is_infected, individuals(state)) >= 1 + before + 3
    end

    @testset "the hazard of a group is the rate summed over its people" begin
        hazard = BackgroundHazard((person, day, _) -> town(person.id) == 2 ? 0.003 : 0.0)
        model = ModelSpec(
            NetworkProcess(adjacency, Exponential(1.0e6); background = hazard);
            progression = _MIXING_PROGRESSION
        )
        state = simulate(model; initial_cases = [1], max_time = 2.0, rng = StableRNG(9))
        result = continue_with_infections!(
            model, state, Dict(2 => 1); max_time = 3.0, group = p -> town(p.id)
        )
        at_risk = n - count(i -> is_infected(i) && i.id > n, individuals(state)) + 1
        @test result.hazard[2] ≈ 0.003 * at_risk rtol = 0.02
    end
end
