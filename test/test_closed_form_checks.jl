using Distributions

# Distributions and models that fail for a reason of their own, to check that
# the closed-form checks let the failure through rather than reading it as
# "no closed form".
struct _UnrelatedFailureModel <: EpiBranch.TransmissionModel end
EpiBranch.single_type_offspring(::_UnrelatedFailureModel) = throw(ArgumentError("unrelated"))

struct _BadMean <: Distributions.ContinuousUnivariateDistribution end
Distributions.mean(::_BadMean) = throw(ArgumentError("unrelated"))

struct _BadCampaign <: EpiBranch.AbstractIntervention end
EpiBranch.has_effect(::_BadCampaign) = true
EpiBranch._campaign(::_BadCampaign, args...; kwargs...) = throw(ArgumentError("unrelated"))

struct _BadOnset end
EpiBranch.onset_law(::_BadOnset) = throw(ArgumentError("unrelated"))

# A support bound and a mean that fail with a `MethodError` of their own.
struct _BuggyLaw <: Distributions.DiscreteUnivariateDistribution end
Base.minimum(::_BuggyLaw) = sin("x")
Base.maximum(::_BuggyLaw) = sin("x")
Distributions.mean(::_BuggyLaw) = sin("x")

# A law with no `minimum`, `maximum` or `mean` of its own.
struct _BareLaw <: Distributions.DiscreteUnivariateDistribution end

# An effect that scales the law, which only some families allow.
struct _HalveR <: EpiBranch.AbstractIntervention end
EpiBranch.analytic_offspring_effect(::_HalveR, offspring) = scale_distribution(offspring, 0.5)

@testset "Closed-form checks" begin
    @testset "An unrelated error reaches the user" begin
        @test_throws "unrelated" EpiBranch.has_single_type_law(_UnrelatedFailureModel())

        iso = Isolation(delay = 1.0, duration = Inf, test_sensitivity = _BadMean())
        spec = ModelSpec(
            BranchingProcess(Poisson(2.0), Gamma(2.0, 2.5));
            attributes = clinical_presentation(incubation_period = LogNormal(1.0, 0.3)),
            interventions = [iso]
        )
        @test_throws "unrelated" EpiBranch._has_closed_form_law(spec)

        counted = ModelSpec(
            BranchingProcess(Binomial(5, 0.3), DiscreteNonParametric([1, 2], [0.5, 0.5]); population_size = 1000);
            interventions = [_BadCampaign()]
        )
        @test_throws "unrelated" EpiBranch.count_rule(counted)

        reported = ModelSpec(
            BranchingProcess(Poisson(2.0), Gamma(2.0, 2.5));
            attributes = [_BadOnset()],
            progression = [Reporting(delay = 1.0, probability = 0.5, from = :onset_time)]
        )
        @test_throws "unrelated" EpiBranch._reporting_closed_form_readable(
            EpiBranch.progression(reported), EpiBranch.attributes(reported)
        )

        @test_throws MethodError EpiBranch._support_bound(minimum, _BuggyLaw())
        @test_throws MethodError EpiBranch._law_mean(_BuggyLaw())
    end

    @testset "Genuine refusals still fall back" begin
        @test !EpiBranch.has_single_type_law(
            BranchingProcess([0.4 0.2; 0.1 0.3], R -> Poisson(R), Exponential(5.0))
        )
        @test EpiBranch._support_bound(minimum, _BareLaw()) === nothing
        @test EpiBranch._support_bound(minimum, Poisson(2.0)) == 0
        d = truncated(Poisson(2.0), 0, 20)
        @test EpiBranch._law_mean(d) ≈ sum(x * pdf(d, x) for x in 0:20)

        # The law with no `mean` or bound sits inside one that has them.
        @test reproduction_number(d + 1) ≈ EpiBranch._law_mean(d) + 1
        @test reproduction_number(MixtureModel([Dirac(0), d], [0.5, 0.5])) ≈ EpiBranch._law_mean(d) / 2
        @test EpiBranch._support_bound(minimum, _BareLaw() + 1) === nothing

        halved(offspring) = ModelSpec(
            BranchingProcess(offspring, Gamma(2.0, 2.5)); interventions = [_HalveR()]
        )
        @test EpiBranch._has_closed_form_law(halved(Poisson(0.8)))
        @test !EpiBranch._has_closed_form_law(halved(Geometric(0.6)))
        @test_throws ArgumentError scale_distribution(Geometric(0.6), 0.5)
        @test !EpiBranch._reporting_closed_form_readable(
            [Reporting(delay = 1.0, probability = 0.5, from = :hospitalised_time)],
            NoAttributes()
        )
    end
end
