using EpiBranch, Distributions, Random, Test

@testset "Constants are checked at construction" begin
    m = BranchingProcess(Poisson(3.0), Exponential(4.0))
    @test_throws ArgumentError simulate(m; max_time = NaN, max_cases = 50, rng = Xoshiro(1))
    @test_throws ArgumentError simulate(m; max_time = -1.0, rng = Xoshiro(1))
    @test_throws ArgumentError MaxTime(NaN)
    @test MaxTime(0.0).t == 0.0

    @test_throws ArgumentError Isolation(delay = NaN, duration = Inf)
    @test_throws ArgumentError Isolation(delay = 1.0, duration = NaN)
    @test_throws ArgumentError Isolation(delay = 1.0, duration = Inf, test_sensitivity = 1.5)
    @test_throws ArgumentError Isolation(
        delay = 1.0, duration = Inf, post_isolation_transmission = -0.1
    )
    @test Isolation(delay = 0.0, duration = Inf, test_sensitivity = 1.0) isa Isolation

    @test_throws ArgumentError MassVaccination(
        leaky_efficacy = 1.5, coverage = 0.5, eligibility_time = 0.0
    )
    @test_throws ArgumentError MassVaccination(
        leaky_efficacy = -1.0, coverage = 0.5, eligibility_time = 0.0
    )
    @test_throws ArgumentError MassVaccination(
        leaky_efficacy = 0.5, coverage = 1.5, eligibility_time = 0.0
    )
    @test_throws ArgumentError RingVaccination(leaky_efficacy = 1.5)
    @test_throws ArgumentError RingVaccination(leaky_efficacy = 0.5, coverage = -0.2)

    @test_throws ArgumentError Transition(
        :x; from = :infection, delay = 1.0, probability = 1.5
    )
    @test_throws ArgumentError Transition(:x; delay = NaN)
    @test_throws ArgumentError Reporting(delay = 1.0, probability = 2.0)
    @test_throws ArgumentError Hospitalisation(delay = 1.0, probability = -0.5)
    @test_throws ArgumentError Death(delay = 1.0, probability = 1.5)
    @test Transition(:x; delay = 1.0, probability = 0.0) isa Transition
end
