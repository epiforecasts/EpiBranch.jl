using Pkg
Pkg.develop(PackageSpec(path = joinpath(@__DIR__, "..", "..")))
Pkg.instantiate()

using Test
using Distributions
using Enzyme
using EpiBranch
using ForwardDiff
using Reactant
using StableRNGs

# The kernel is hand-written because `Distributions` constructors need a `Real`.
struct ExponentialRate{T} <: ContinuousUnivariateDistribution
    rate::T
end
Base.minimum(::ExponentialRate) = 0.0
Base.maximum(::ExponentialRate) = Inf
Distributions.partype(k::ExponentialRate) = typeof(k.rate)
EpiBranch.SurvivalDistributions.cumhazard(k::ExponentialRate, t::Real) = k.rate * t
EpiBranch.SurvivalDistributions.loghazard(k::ExponentialRate, t::Real) = log(k.rate) + zero(t)
Distributions.logpdf(k::ExponentialRate, t::Real) = log(k.rate) - k.rate * t
Distributions.logccdf(k::ExponentialRate, t::Real) = -k.rate * t

@testset "Likelihood data types convert for Reactant" begin
    rng = StableRNG(11)
    spec = ModelSpec(
        HouseholdProcess(rand(rng, 2:5, 20), Weibull(1.5, 5.0));
        progression = [
            Transition(
                :recovered; from = :infection, delay = Gamma(6, 1.0),
                terminal = true
            ),
        ]
    )
    data = household_infections(simulate(spec; rng = rng), spec)
    layout = EpiBranch.compile_contact_pairs(data)
    pairs = EpiBranch.PairwiseSurvivalData(
        [1, 1, 2], [0.0, 1.0, 0.0], [1.0, 2.0, 3.0], [false, true, false]
    )

    rdata = Reactant.to_rarray(data)
    @test rdata isa HouseholdInfections
    @test rdata.household_of isa Reactant.AbstractConcreteArray
    @test isequal(Array(rdata.infection_time), data.infection_time)
    @test Array(rdata.is_index) == data.is_index

    rlayout = Reactant.to_rarray(layout)
    @test rlayout isa EpiBranch.ContactPairsLayout
    @test rlayout.sus isa Reactant.AbstractConcreteArray
    @test Array(rlayout.infector) == layout.infector

    rpairs = Reactant.to_rarray(pairs)
    @test rpairs isa EpiBranch.PairwiseSurvivalData
    @test Array(rpairs.stop) == pairs.stop

    # The data and layout are constants of the compiled function. Only the
    # kernel parameter is traced.
    loglik(rate) = pairwise_surv_loglik(ExponentialRate(rate), data, layout)
    rate = ConcreteRNumber(0.25)
    compiled = Reactant.@compile loglik(rate)
    @test Float64(compiled(rate)) ≈ loglik(0.25)

    grad(rate) = Enzyme.gradient(Enzyme.Reverse, loglik, rate)[1]
    compiled_grad = Reactant.@compile grad(rate)
    @test Float64(compiled_grad(rate)) ≈ ForwardDiff.derivative(loglik, 0.25)
end
