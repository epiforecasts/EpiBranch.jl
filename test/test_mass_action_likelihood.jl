using Distributions
using StableRNGs

# Tests for the mass-action infection layer and likelihood of HomogeneousProcess
# and MixingProcess: the layer read out of a simulation, agreement with a direct
# evaluation of the density, and the fixed-β fast path against the pairwise one.

# The density written out without the pairwise machinery of the package: initial cases
# are given, every other host contributes the log of its total hazard at its
# infection time, and every host a hazard over the time it was exposed.
function _mass_action_reference(data, rate)
    n = length(data)
    open, close, t = data.infectious_time, data.removal_time, data.infection_time
    infected = .!isnan.(t)
    function exposure(j, upto)
        total = 0.0
        for i in 1:n
            (i == j || !infected[i]) && continue
            overlap = min(close[i], upto) - open[i]
            overlap > 0 && (total += rate(data.group[i], data.group[j]) * overlap)
        end
        return total
    end
    ll = 0.0
    for j in 1:n
        data.is_index[j] && continue
        if infected[j]
            h = sum(
                rate(data.group[i], data.group[j])
                    for i in 1:n if i != j && infected[i] && open[i] < t[j] <= close[i];
                init = 0.0
            )
            ll += log(h) - exposure(j, t[j])
        else
            ll -= exposure(j, Inf)
        end
    end
    return ll
end

@testset "mass-action likelihood" begin
    N, β = 120, 1.6
    prog = [
        Transition(:infectious; from = :infection, delay = LogNormal(0.2, 0.3)),
        Transition(:recovered; from = :infectious, delay = Exponential(1.0), terminal = true),
    ]
    homog = ModelSpec(
        HomogeneousProcess(; transmission_rate = β, population_size = N); progression = prog
    )
    state = simulate(homog; n_initial = 3, rng = StableRNG(4))
    data = infections(state, homog)

    @testset "the layer reads the simulation" begin
        @test data isa MassActionInfections
        @test data isa InfectionLayer
        @test length(data) == N
        @test count(data.is_index) == 3
        infected = .!isnan.(data.infection_time)
        @test count(infected) == count(is_infected, individuals(state))
        @test all(data.group .== Ref(()))
        @test infections(state, homog.process).group == data.group
    end

    @testset "a homogeneous model matches the direct density" begin
        direct = _mass_action_reference(data, (_, _) -> β / N)
        @test loglikelihood(data, homog) ≈ direct
        @test loglikelihood(data, homog.process) ≈ direct
        # The one-group mixing model takes the pairwise route to the same value.
        mixed = MixingProcess(; population_size = N, rate = (_, _) -> β / N)
        @test loglikelihood(data, mixed) ≈ direct
    end

    @testset "a calendar of constant β takes the pairwise route to the same value" begin
        scheduled = HomogeneousProcess(;
            transmission_rate = β, calendar = Steps([5.0], [1.0, 1.0]), population_size = N
        )
        @test loglikelihood(data, scheduled) ≈ loglikelihood(data, homog)
    end

    @testset "the likelihood is differentiable in β" begin
        f(b) = loglikelihood(
            data, HomogeneousProcess(; transmission_rate = b, population_size = N)
        )
        h = 1.0e-5
        g = (f(β + h) - f(β - h)) / 2h
        @test isfinite(g)
        @test f(β) > f(3β)
    end

    @testset "mixing groups each have their own rate" begin
        rates = [3.0 0.4; 0.4 0.4]
        mixing = ModelSpec(
            MixingProcess(;
                population = Population([60, 60]), mixing_by = (:band,),
                mixing = FrequencyDependent(rates)
            );
            progression = prog
        )
        st = simulate(mixing; n_initial = 3, rng = StableRNG(7))
        d = infections(st, mixing)
        @test Set(d.group) == Set([(1,), (2,)])
        pair_rate(a, b) = mixing.process.rate(a, b)
        @test loglikelihood(d, mixing) ≈ _mass_action_reference(d, pair_rate)
    end

    @testset "a population of another size is refused" begin
        @test_throws ArgumentError loglikelihood(
            data,
            HomogeneousProcess(; transmission_rate = β, population_size = N + 1)
        )
    end

    @testset "introductions are refused rather than ignored" begin
        intro = IntroductionHazard(rate = 0.05)
        @test_throws ArgumentError loglikelihood(
            data,
            HomogeneousProcess(;
                transmission_rate = β, population_size = N, introductions = intro
            )
        )
        @test_throws ArgumentError loglikelihood(
            data,
            ModelSpec(
                HomogeneousProcess(;
                    transmission_rate = β, population_size = N,
                    calendar = nothing, introductions = intro
                ); progression = prog
            )
        )
    end

    @testset "components the layer cannot represent are refused" begin
        spec = ModelSpec(
            HomogeneousProcess(; transmission_rate = β, population_size = N);
            progression = prog, interventions = [Isolation(; delay = 1.0, duration = Inf)]
        )
        @test isfinite(loglikelihood(data, spec))
        struct _Unknown <: AbstractIntervention end
        refused = ModelSpec(
            HomogeneousProcess(; transmission_rate = β, population_size = N);
            progression = prog, interventions = [_Unknown()]
        )
        @test_throws ArgumentError loglikelihood(data, refused)
    end

    @testset "isolation that ends or leaks and infectiousness efficacy match the pairwise route" begin
        sir = [Transition(:recovered; from = :infection, delay = Exponential(3.0), terminal = true)]
        attributes = clinical_presentation(incubation_period = Exponential(1.0))
        effects = [
            Isolation(delay = 0.5, duration = 1.0),
            Isolation(delay = 0.5, duration = Inf, post_isolation_transmission = 0.4),
            Isolation(delay = 0.5, duration = Inf),
            MassVaccination(
                leaky_efficacy = 0.0, infectiousness_efficacy = 0.5, eligibility_time = 0.0
            ),
        ]
        for effect in effects
            build(; kw...) = ModelSpec(
                HomogeneousProcess(; transmission_rate = 1.5, population_size = 25, kw...);
                attributes, progression = sir, interventions = [effect]
            )
            fast = build()
            pairwise = build(; calendar = Steps([5.0], [1.0, 1.0]))
            d = mass_action_infections(simulate(fast; rng = StableRNG(1), n_initial = 1), fast)
            @test loglikelihood(d, fast) ≈ loglikelihood(d, pairwise)
        end
    end

    @testset "MassActionHazard refuses what its schedule cannot count" begin
        sir = [Transition(:recovered; from = :infection, delay = Exponential(3.0), terminal = true)]
        spec = ModelSpec(
            HomogeneousProcess(; transmission_rate = 1.5, population_size = 25);
            attributes = clinical_presentation(incubation_period = Exponential(1.0)),
            progression = sir, interventions = [Isolation(delay = 0.5, duration = 1.0)]
        )
        d = mass_action_infections(simulate(spec; rng = StableRNG(1), n_initial = 1), spec)
        hazard = MassActionHazard(; transmission_rate = 1.5, population_size = 25)
        @test_throws ArgumentError pairwise_surv_loglik(Exponential(1.0), d; external_hazard = hazard)
    end
end

@testset "the deprecated names still work" begin
    homog = ModelSpec(HomogeneousProcess(; transmission_rate = 1.0, population_size = 20))
    state = simulate(homog; n_initial = 2, rng = StableRNG(1))
    @test_deprecated mass_action_infections(state, homog)
    @test (@test_deprecated mass_action_infections(state, homog)).group == infections(state, homog).group
    adjacency = [[2], [1, 3], [2]]
    layer = infections(simulate(NetworkProcess(adjacency, Exponential(2.0)); rng = StableRNG(2)), NetworkProcess(adjacency, Exponential(2.0)))
    @test_deprecated compile_household_pairs(layer)
    @test RoutedNetworkInfections === RoutedInfections

    network = ModelSpec(NetworkProcess(adjacency, Exponential(2.0)))
    household = ModelSpec(HouseholdProcess(fill(3, 4), Exponential(2.0)))
    routed = ModelSpec(RoutedNetwork([RouteWindow(:community; kernel = Exponential(2.0), reach = adjacency)]))
    same(a, b) = all(isequal(getfield(a, f), getfield(b, f)) for f in fieldnames(typeof(a)))
    for (old, model) in (
            (network_infections, network), (household_infections, household),
            (routed_network_infections, routed),
        )
        run = simulate(model; rng = StableRNG(3))
        @test same((@test_deprecated old(run, model)), infections(run, model))
    end
end
