# Tests for transmission beside the contacts of a NetworkProcess: `mixing`, a
# `NetworkMixing` among everyone, and `BackgroundHazard`, a hazard with no source.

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

# The town and an age of each person, as attributes.
_town_attributes(n) = (rng, ind) -> begin
    ind.state[:town] = ind.id <= n ? 1 : 2
    ind.state[:age] = isodd(ind.id) ? 20 : 70
    return nothing
end

_in_town_2(state, n) = count(i -> is_infected(i) && i.id > n, individuals(state))
_routes(state) = filter(!ismissing, linelist(state).infection_route)
_by(state, route) = [
    i for i in individuals(state)
        if is_infected(i) && get(i.state, :infection_route, nothing) === route
]

@testset "NetworkProcess mixing" begin
    n = 200
    adjacency = _two_towns(n)
    town(id) = id <= n ? 1 : 2
    attributes = _town_attributes(n)
    build(mixing; kwargs...) = ModelSpec(
        NetworkProcess(adjacency, Exponential(10.0); mixing);
        progression = _MIXING_PROGRESSION, attributes, kwargs...
    )
    plain = ModelSpec(
        NetworkProcess(adjacency, Exponential(10.0)); progression = _MIXING_PROGRESSION
    )
    # No mixing inside a town and a little between the towns.
    between = NetworkMixing(;
        mixing_by = (:town,), rate = (a, b) -> a == b ? 0.0 : 1.0e-4
    )
    mixed = build(between)

    @testset "infection crosses between unlinked towns, recorded as mixing" begin
        without = simulate(plain; initial_cases = [1], max_time = 30.0, rng = StableRNG(2))
        @test _in_town_2(without, n) == 0
        state = simulate(mixed; initial_cases = [1], max_time = 30.0, rng = StableRNG(2))
        @test _in_town_2(state, n) > 0
        @test Set(_routes(state)) == Set(["network", "mixing"])
        @test !isempty(_by(state, :mixing))
        @test all(i -> i.id > n, filter(i -> i.parent_id == 1, _by(state, :mixing)))
    end

    @testset "the rate of a group pair is that of mass action" begin
        # One case with a fixed infectious period of five days infects each person in the
        # other town with probability 1 - exp(-5r), with or without a constant `keep`.
        r = 0.004
        fixed = [Transition(:recovered; from = :infection, delay = 5.0, terminal = true)]
        first_generation(mixing) = sum(
            count(
                i -> i.parent_id == 1 && i.id > n, _by(
                    simulate(
                        ModelSpec(
                            NetworkProcess(adjacency, Exponential(1.0e9); mixing);
                            progression = fixed, attributes
                        );
                        initial_cases = [1], max_time = 5.0, rng = StableRNG(s)
                    ), :mixing
                )
            ) for s in 1:60
        ) / 60
        plain_rate = NetworkMixing(; mixing_by = (:town,), rate = (a, b) -> a == b ? 0.0 : r)
        halved = NetworkMixing(;
            mixing_by = (:town,), rate = (a, b) -> a == b ? 0.0 : r, keep = (i, j, t) -> 0.5
        )
        @test first_generation(plain_rate) ≈ n * (1 - exp(-5r)) atol = 0.5
        @test first_generation(halved) ≈ n * (1 - exp(-2.5r)) atol = 0.5
    end

    @testset "keep reads both people and the day" begin
        everywhere(keep) = NetworkMixing(;
            mixing_by = (:town,), rate = (a, b) -> a == b ? 0.0 : 1.0e-3, keep
        )
        aged = build(everywhere((infector, target, day) -> target.state[:age] == 70 ? 1.0 : 0.0))
        state = simulate(aged; initial_cases = [1], max_time = 30.0, rng = StableRNG(3))
        by_mixing = _by(state, :mixing)
        @test !isempty(by_mixing)
        @test all(i -> iseven(i.id), by_mixing)

        early = build(everywhere((infector, target, day) -> day < 5.0 ? 1.0 : 0.0))
        times = Float64[]
        for seed in 1:6
            state = simulate(early; initial_cases = [1, 2, 3], max_time = 30.0, rng = StableRNG(seed))
            append!(times, [i.infection_time for i in _by(state, :mixing)])
        end
        @test !isempty(times)
        @test all(<(5.0), times)

        # A contact a vaccine blocks is redrawn, and the redraw is thinned as well.
        vaccine = MassVaccination(leaky_efficacy = 0.9, eligibility_time = -100.0, coverage = 1.0)
        fast = NetworkMixing(;
            mixing_by = (:town,), rate = (a, b) -> a == b ? 0.0 : 0.05,
            keep = (infector, target, day) -> day < 5.0 ? 1.0 : 0.0
        )
        blocked = build(fast; interventions = [vaccine])
        times = Float64[]
        for seed in 1:6
            state = simulate(blocked; initial_cases = [1, 2, 3], max_time = 30.0, rng = StableRNG(seed))
            append!(times, [i.infection_time for i in _by(state, :mixing)])
        end
        @test !isempty(times)
        @test all(<(5.0), times)

        high = build(everywhere((infector, target, day) -> 2.0))
        @test_throws ArgumentError simulate(
            high; initial_cases = [1], max_time = 30.0, rng = StableRNG(1)
        )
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
        everyone = NetworkMixing(; rate = (_, _) -> 1.0e-3)
        traced_model = ModelSpec(
            NetworkProcess(households, Exponential(4.0); mixing = everyone);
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
            mixing_cases += length(_by(state, :mixing))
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

    @testset "arguments are checked" begin
        @test_throws ArgumentError NetworkProcess(
            adjacency, Exponential(10.0); mixing = Exponential(1.0e4)
        )
        @test_throws ArgumentError NetworkProcess(
            adjacency, Exponential(10.0); background = 1.0
        )
        @test_throws ArgumentError NetworkMixing(; rate = 1.0)
        @test_throws ArgumentError NetworkMixing(; rate = (a, b) -> 1.0, keep = 0.5)
    end

    @testset "continue_with_infections! reaches a person at risk only through mixing" begin
        faint = build(
            NetworkMixing(; mixing_by = (:town,), rate = (a, b) -> a == b ? 0.0 : 1.0e-8)
        )
        state = simulate(faint; initial_cases = [1, 101], max_time = 20.0, rng = StableRNG(6))
        @test _in_town_2(state, n) == 0
        result = continue_with_infections!(
            faint, state, Dict(2 => 1, 1 => 1); max_time = 21.0, group = p -> town(p.id)
        )
        @test _in_town_2(state, n) == 1
        @test result.hazard[2] > 0
        added = [i for i in individuals(state) if is_infected(i) && i.infection_time > 20.0]
        @test length(added) == 2
        @test any(i -> i.id > n && i.state[:infection_route] === :mixing, added)
        @test result.at_risk[2] == n
        # The run goes on afterwards.
        simulate(faint, state; max_time = 25.0)
        @test count(is_infected, individuals(state)) >= 1 + 1 + 2
        # Without mixing the same request cannot be placed.
        bare = simulate(plain; initial_cases = [1, 101], max_time = 20.0, rng = StableRNG(6))
        @test_throws ArgumentError continue_with_infections!(
            plain, bare, Dict(2 => 1); max_time = 21.0, group = p -> town(p.id)
        )
    end

    @testset "the hazard of a group is the kept share of the mixing rate" begin
        # A `keep` of 0.3 on a rate of 0.01 per pair gives 0.003 per infectious person and
        # person at risk.
        kept = ModelSpec(
            NetworkProcess(
                adjacency, Exponential(1.0e9);
                mixing = NetworkMixing(;
                    mixing_by = (:town,), rate = (a, b) -> a == b ? 0.0 : 0.01,
                    keep = (i, j, t) -> 0.3
                )
            ); progression = _MIXING_PROGRESSION, attributes
        )
        state = simulate(kept; initial_cases = [1], max_time = 1.0, rng = StableRNG(9))
        at_risk = n - _in_town_2(state, n)
        result = continue_with_infections!(
            kept, state, Dict(2 => 1); max_time = 2.0, group = p -> town(p.id)
        )
        infectious = 1
        @test result.hazard[2] ≈ 0.003 * infectious * at_risk rtol = 0.05
    end

    @testset "given infections can name an infector outside the listed contacts" begin
        everyone = build(NetworkMixing(; rate = (_, _) -> 1.0e-6))
        state = simulate(everyone; initial_cases = [1], max_time = 3.0, rng = StableRNG(7))
        target = n + 7
        continue_with_infections!(
            everyone, state, [(id = target, time = 3.5, infector = 1)]; max_time = 4.0
        )
        person = individuals(state)[target]
        @test is_infected(person)
        @test person.parent_id == 1
        @test person.state[:infection_route] === :mixing
    end

    @testset "a person infected in a step goes on to infect through mixing" begin
        slow = ModelSpec(
            NetworkProcess(
                adjacency, Exponential(10.0);
                mixing = NetworkMixing(; mixing_by = (:town,), rate = (a, b) -> a == b ? 0.0 : 0.004)
            );
            progression = [Transition(:recovered; from = :infection, delay = 5.0, terminal = true)],
            attributes
        )
        children = 0
        for seed in 1:12
            state = simulate(slow; initial_cases = [1], max_time = 3.0, rng = StableRNG(seed))
            state.continuation === nothing && continue
            target = findfirst(i -> i.id > n && !is_infected(i), individuals(state))
            target === nothing && continue
            continue_with_infections!(
                slow, state, [(id = target, time = 3.5, infector = 1)]; max_time = 4.0
            )
            simulate(slow, state; max_time = 12.0)
            children += count(
                i -> is_infected(i) && i.parent_id == target &&
                    i.state[:infection_route] === :mixing, individuals(state)
            )
        end
        @test children > 0
    end

    @testset "continue_with_infections! accepts mixing with contact tracing" begin
        clinical = clinical_presentation(
            incubation_period = LogNormal(0.0, 0.3), prob_asymptomatic = 0.0
        )
        ivs = [
            Isolation(delay = Exponential(0.5), duration = Inf),
            ContactTracing(probability = 1.0, delay = Exponential(0.2), action = FlagOnly()),
        ]
        model = ModelSpec(
            NetworkProcess(
                adjacency, Exponential(4.0);
                mixing = NetworkMixing(; rate = (_, _) -> 1.0e-4)
            ); progression = _MIXING_PROGRESSION, interventions = ivs,
            attributes = [clinical, attributes]
        )
        state = simulate(model; initial_cases = [1, 201], max_time = 3.0, rng = StableRNG(4))
        before = count(is_infected, individuals(state))
        continue_with_infections!(
            model, state, Dict(:all => 1); max_time = 4.0, group = Returns(:all)
        )
        @test count(is_infected, individuals(state)) == before + 1
    end

    @testset "the likelihood refuses it" begin
        state = simulate(mixed; initial_cases = [1], max_time = 10.0, rng = StableRNG(1))
        @test_throws ArgumentError infections(state, mixed)
        @test_throws ArgumentError loglikelihood(
            NetworkInfections(adjacency, fill(NaN, 2n), fill(NaN, 2n), fill(Inf, 2n), falses(2n)),
            mixed.process
        )
    end
end

@testset "BackgroundHazard" begin
    n = 100
    adjacency = _two_towns(n; extra = 100, rng = StableRNG(12))
    town(id) = id <= n ? 1 : 2
    attributes = _town_attributes(n)
    counts(state, day) = Dict(
        g => count(p -> is_infected(p) && town(p.id) == g, individuals(state)) for g in 1:2
    )
    build(hazard, kernel = Exponential(1.0e9); kwargs...) = ModelSpec(
        NetworkProcess(adjacency, kernel; background = hazard);
        progression = _MIXING_PROGRESSION, attributes, kwargs...
    )

    @testset "a rate that reads the run so far" begin
        # Each earlier infection in a town raises everyone's rate there, and nobody is
        # at risk in a town with none.
        hazard = BackgroundHazard(
            (person, day, c) -> min(1.0, 0.2 * c[town(person.id)]); rate = 0.01, summary = counts
        )
        state = simulate(
            build(hazard, Exponential(1.0e6)); initial_cases = [1], max_time = 30.0,
            rng = StableRNG(1)
        )
        infected = [i for i in individuals(state) if is_infected(i)]
        @test length(infected) > 5
        @test all(i -> i.id <= n, infected)
        @test Set(_routes(state)) == Set(["background"])
        @test all(i -> i.state[:infection_route] === :background, filter(i -> i.id != 1, infected))
    end

    @testset "a finite time limit is needed" begin
        hazard = BackgroundHazard((person, day, _) -> 1.0; rate = 0.01)
        @test_throws ArgumentError simulate(build(hazard); initial_cases = [1])
    end

    @testset "a constant share gives the expected number of infections" begin
        rate, share = 0.02, 0.5
        hazard = BackgroundHazard((person, day, _) -> share; rate)
        runs = [
            count(
                is_infected,
                individuals(simulate(build(hazard); n_initial = 1, max_time = 20.0, rng = StableRNG(s)))
            ) for s in 1:40
        ]
        expected = 1 + (2n - 1) * (1 - exp(-rate * share * 20.0))
        @test isapprox(sum(runs) / length(runs), expected; atol = 1.0)
    end

    @testset "a share above 1 is refused" begin
        hazard = BackgroundHazard((person, day, _) -> 2.0; rate = 0.01)
        @test_throws ArgumentError simulate(
            build(hazard); initial_cases = [1], max_time = 20.0, rng = StableRNG(1)
        )
    end

    @testset "a continued run agrees with one run straight through" begin
        hazard = BackgroundHazard(
            (person, day, c) -> min(1.0, 0.1 * c[town(person.id)] + 0.01); rate = 0.01,
            summary = counts
        )
        model = build(hazard, Exponential(10.0))
        straight = simulate(model; initial_cases = [1], max_time = 25.0, rng = StableRNG(3))
        paused = simulate(model; initial_cases = [1], max_time = 9.5, rng = StableRNG(3))
        simulate(model, paused; max_time = 25.0)
        infected_times(s) = [i.infection_time for i in individuals(s) if is_infected(i)]
        @test infected_times(paused) == infected_times(straight)
    end

    @testset "a vaccinated person is protected from it" begin
        hazard = BackgroundHazard((person, day, _) -> 1.0; rate = 0.05)
        vaccine = MassVaccination(leaky_efficacy = 1.0, eligibility_time = -100.0, coverage = 1.0)
        state = simulate(
            build(hazard; interventions = [vaccine]); initial_cases = [1], max_time = 20.0,
            rng = StableRNG(2)
        )
        @test count(is_infected, individuals(state)) == 1
    end

    @testset "the likelihood refuses it" begin
        hazard = BackgroundHazard((person, day, _) -> 1.0; rate = 0.01)
        model = build(hazard, Exponential(10.0))
        state = simulate(model; initial_cases = [1], max_time = 10.0, rng = StableRNG(1))
        @test_throws ArgumentError loglikelihood(infections(state, model), model)
    end

    @testset "continue_with_infections! reaches a person at risk only through it" begin
        hazard = BackgroundHazard(
            (person, day, c) -> min(1.0, 0.2 + 0.5 * c[town(person.id)]); rate = 0.001,
            summary = counts
        )
        model = build(hazard)
        state = simulate(model; initial_cases = [1], max_time = 15.0, rng = StableRNG(8))
        before = _in_town_2(state, n)
        result = continue_with_infections!(
            model, state, Dict(2 => 2, 1 => 1); max_time = 16.0, group = p -> town(p.id)
        )
        @test _in_town_2(state, n) == before + 2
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
        hazard = BackgroundHazard(
            (person, day, _) -> town(person.id) == 2 ? 0.3 : 0.0; rate = 0.01
        )
        model = build(hazard, Exponential(1.0e6))
        state = simulate(model; initial_cases = [1], max_time = 2.0, rng = StableRNG(9))
        result = continue_with_infections!(
            model, state, Dict(2 => 1); max_time = 3.0, group = p -> town(p.id)
        )
        at_risk = n - _in_town_2(state, n) + 1
        @test result.hazard[2] ≈ 0.003 * at_risk rtol = 0.02
    end

    @testset "given infections cannot be background ones" begin
        hazard = BackgroundHazard((person, day, _) -> 1.0; rate = 0.01)
        model = build(hazard)
        state = simulate(model; initial_cases = [1], max_time = 2.0, rng = StableRNG(9))
        @test_throws ArgumentError continue_with_infections!(
            model, state, [(id = n + 3, time = 2.5, infector = 1)]; max_time = 3.0
        )
    end
end

@testset "mixing and a background hazard together" begin
    n = 100
    adjacency = _two_towns(n; extra = 100, rng = StableRNG(12))
    town(id) = id <= n ? 1 : 2
    attributes = _town_attributes(n)
    model = ModelSpec(
        NetworkProcess(
            adjacency, Exponential(1.0e9);
            mixing = NetworkMixing(; mixing_by = (:town,), rate = (a, b) -> a == b ? 0.0 : 1.0e-6),
            background = BackgroundHazard((person, day, _) -> 1.0; rate = 1.0e-4)
        ); progression = _MIXING_PROGRESSION, attributes
    )
    state = simulate(model; initial_cases = [1], max_time = 10.0, rng = StableRNG(3))
    result = continue_with_infections!(
        model, state, Dict(2 => 2); max_time = 11.0, group = p -> town(p.id)
    )
    @test _in_town_2(state, n) >= 2
    @test result.hazard[2] > 0
end
