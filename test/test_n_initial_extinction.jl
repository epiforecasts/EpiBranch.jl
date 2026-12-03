using Distributions: DiscreteNonParametric, Poisson, Dirac

@testset "extinction_probability n_initial" begin
    q = extinction_probability(2.0, 0.3)
    @test extinction_probability(2.0, 0.3; n_initial = 3) ≈ q^3
    @test extinction_probability(NegBin(2.0, 0.3); n_initial = 3) ≈ q^3
    @test extinction_probability(Poisson(2.0); n_initial = 2) ≈
        extinction_probability(Poisson(2.0))^2
    @test epidemic_probability(2.0, 0.3; n_initial = 3) ≈ 1 - q^3
    @test epidemic_probability(NegBin(2.0, 0.3); n_initial = 3) ≈
        probability_contain(2.0, 0.3; n_initial = 3) |> x -> 1 - x
    @test extinction_probability(0.5, 1.0; n_initial = 4) == 1.0
    @test_throws ArgumentError extinction_probability(2.0, 0.3; n_initial = 0)
end

@testset "n_initial with ClusterMixed" begin
    # θ straddles R = 1, giving an extinction probability that varies with θ.
    mixing = DiscreteNonParametric([0.5, 3.0], [0.5, 0.5])
    cm = ClusterMixed(Poisson, mixing)
    q = 0.5 * 1.0 + 0.5 * extinction_probability(Poisson(3.0))
    @test extinction_probability(cm) ≈ q
    @test extinction_probability(cm; n_initial = 3) ≈ q^3
    @test_throws ArgumentError extinction_probability(cm; n_initial = 0)
end

@testset "n_initial with models and multi-type offspring" begin
    model = BranchingProcess(NegBin(2.0, 0.3))
    @test extinction_probability(model; n_initial = 2) ≈
        extinction_probability(2.0, 0.3)^2
    @test epidemic_probability(model; n_initial = 2) ≈
        1 - extinction_probability(2.0, 0.3)^2
    mt = EpiBranch.MultiTypeOffspring([1.2 0.3; 0.3 1.2], R -> NegBin(R, 0.5))
    @test extinction_probability(mt; n_initial = 1) == extinction_probability(mt)
    @test_throws ArgumentError extinction_probability(mt; n_initial = 2)
    @test_throws ArgumentError epidemic_probability(mt; n_initial = 2)
end

@testset "extinction_probability with k = Inf and R = 0" begin
    @test extinction_probability(2.0, Inf) ≈ 0.20318786 atol = 1.0e-7
    @test extinction_probability(2.0, Inf) ≈ extinction_probability(Poisson(2.0))
    @test extinction_probability(2.0, Inf; n_initial = 3) ≈
        extinction_probability(Poisson(2.0))^3
    @test extinction_probability(2.0, 1.0e8) ≈ extinction_probability(2.0, Inf) atol = 1.0e-6
    @test extinction_probability(0.5, Inf) == 1.0
    @test extinction_probability(0.0, 0.5) == 1.0
    @test extinction_probability(0.0, 0.5) == extinction_probability(Poisson(0.0))
    @test extinction_probability(0.0, Inf) == 1.0
    @test_throws ArgumentError extinction_probability(-0.5, 1.0)
    @test_throws ArgumentError extinction_probability(2.0, NaN)
end

@testset "extinction_probability with exactly one offspring" begin
    @test extinction_probability(Dirac(1)) == 0.0
    @test extinction_probability(DiscreteNonParametric([1], [1.0])) == 0.0
    @test extinction_probability(Dirac(1); n_initial = 3) == 0.0
    @test epidemic_probability(Dirac(1)) == 1.0
    @test extinction_probability(DiscreteNonParametric([0, 1], [0.5, 0.5])) == 1.0
    @test extinction_probability(Dirac(0)) == 1.0
end
