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

# Support bounds that fail with a `MethodError` of their own.
struct _BuggyLaw <: Distributions.DiscreteUnivariateDistribution end
Base.minimum(::_BuggyLaw) = sin("x")
Base.maximum(::_BuggyLaw) = sin("x")

# A law whose bounds work, so only its mean can raise the error.
struct _BuggyMean <: Distributions.DiscreteUnivariateDistribution end
Base.minimum(::_BuggyMean) = 0
Base.maximum(::_BuggyMean) = 1
Distributions.pdf(::_BuggyMean, x::Real) = 0.5
Distributions.mean(::_BuggyMean) = sin("x")

# A mean that calls a function wrongly with ordinary numbers.
struct _BuggyNumberMean <: Distributions.DiscreteUnivariateDistribution end
Base.minimum(::_BuggyNumberMean) = 0
Base.maximum(::_BuggyNumberMean) = 3
Distributions.pdf(::_BuggyNumberMean, x::Real) = 0.25
Distributions.mean(::_BuggyNumberMean) = sin(1.0, 2)

# A law with no `minimum`, `maximum` or `mean` of its own.
struct _BareLaw <: Distributions.DiscreteUnivariateDistribution end

# An effect that scales the law, which only some families allow.
struct _HalveR <: EpiBranch.AbstractIntervention end
EpiBranch.analytic_offspring_effect(::_HalveR, offspring) = scale_distribution(offspring, 0.5)

# An effect that is exact only when it is in place from the start.
struct _PartialClosure <: EpiBranch.AbstractIntervention
    from_start::Bool
end
EpiBranch.analytic_offspring_effect(iv::_PartialClosure, offspring) =
    iv.from_start ? scale_distribution(offspring, 0.5) : nothing

# The same, given the model as well, and failing for a reason of its own.
struct _BadEffect <: EpiBranch.AbstractIntervention end
EpiBranch.analytic_offspring_effect(::_BadEffect, offspring, spec) = throw(ArgumentError("unrelated"))

# An effect that handles the refusal of `scale_distribution` itself.
struct _HandlesRefusal <: EpiBranch.AbstractIntervention end
function EpiBranch.analytic_offspring_effect(::_HandlesRefusal, offspring)
    return try
        scale_distribution(offspring, 0.5)
    catch err
        err isa ArgumentError || rethrow()
        Poisson(0.5 * mean(offspring))
    end
end

# A vaccine whose share of asymptomatic cases is not known in closed form.
struct _UnknownShare <: EpiBranch.AbstractIntervention end
EpiBranch.removes_onsets(::_UnknownShare) = true
EpiBranch.analytic_offspring_effect(::_UnknownShare, offspring) = offspring
EpiBranch.analytic_asymptomatic_share(::_UnknownShare) = nothing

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

        own_error = ModelSpec(
            BranchingProcess(Poisson(0.8), Gamma(2.0, 2.5)); interventions = [_BadEffect()]
        )
        @test_throws "unrelated" loglikelihood(ChainSizes([1, 2]), own_error)

        # Ctrl-C while a generation-time function runs.
        interrupted = ModelSpec(
            BranchingProcess(Poisson(0.5), ind -> throw(InterruptException()));
            attributes = clinical_presentation(incubation_period = LogNormal(1.0, 0.3)),
            interventions = [Isolation(delay = 1.0, duration = Inf)]
        )
        @test_throws InterruptException EpiBranch._has_closed_form_law(interrupted)

        # The same while the check runs an attribute builder.
        @test_throws InterruptException EpiBranch._reporting_closed_form_readable(
            [Reporting(delay = 1.0, probability = 0.5, from = :onset_time)],
            [clinical_presentation(incubation_period = (rng, ind) -> throw(InterruptException()))]
        )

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
        @test_throws MethodError EpiBranch._law_mean(_BuggyMean())
        @test_throws MethodError EpiBranch._law_mean(_BuggyNumberMean())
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

        # The mean of a censored Poisson needs a gamma cdf that has no `BigFloat` method.
        @test reproduction_number(censored(Poisson(big"0.9"); upper = 3)) ≈
            3 - sum((3 - x) * pdf(Poisson(0.9), x) for x in 0:2)

        # The mean of a censored law needs a `logpdf`, which this law does not have.
        inner = truncated(PoissonLognormal(-0.5, 0.5), 0, 8)
        @test reproduction_number(censored(inner; upper = 3)) ≈
            sum(min(x, 3) * pdf(inner, x) for x in 0:8)

        halved(offspring) = ModelSpec(
            BranchingProcess(offspring, Gamma(2.0, 2.5)); interventions = [_HalveR()]
        )
        @test EpiBranch._has_closed_form_law(halved(Poisson(0.8)))
        @test !EpiBranch._has_closed_form_law(halved(Geometric(0.6)))
        @test_throws ArgumentError scale_distribution(Geometric(0.6), 0.5)

        handled = ModelSpec(
            BranchingProcess(Geometric(0.6), Gamma(2.0, 2.5)); interventions = [_HandlesRefusal()]
        )
        @test loglikelihood(ChainSizes([1, 2, 1, 3]), handled) ≈
            loglikelihood(ChainSizes([1, 2, 1, 3]), Poisson(0.5 * mean(Geometric(0.6))))

        closure(from_start) = ModelSpec(
            BranchingProcess(Poisson(0.8), Gamma(2.0, 2.5));
            interventions = [_PartialClosure(from_start)]
        )
        sizes = ChainSizes([1, 2, 1, 3])
        @test loglikelihood(sizes, closure(true)) ≈ loglikelihood(sizes, Poisson(0.4))
        @test !EpiBranch._has_closed_form_law(closure(false))
        @test isfinite(loglikelihood(sizes, closure(false)))
        @test isfinite(loglikelihood(ChainLengths([1, 2, 1]), closure(false)))
        @test chain_size_distribution(closure(false)) isa Distribution
        @test_throws r"_PartialClosure.*returned `nothing`" extinction_probability(closure(false))

        unknown = ModelSpec(
            BranchingProcess(Poisson(0.8), Gamma(2.0, 2.5));
            attributes = clinical_presentation(incubation_period = LogNormal(1.0, 0.3)),
            interventions = [Isolation(delay = 1.0, duration = Inf), _UnknownShare()]
        )
        @test !EpiBranch._has_closed_form_law(unknown)
        @test isfinite(loglikelihood(sizes, unknown))
        @test_throws r"_UnknownShare.*returned `nothing`" extinction_probability(unknown)

        # A generation-time function can need more than the check's probe case holds.
        needs_age(ind) = haskey(ind.state, :age) ? Gamma(2.0, 2.5) :
            throw(ArgumentError("generation time needs :age"))
        by_age = ModelSpec(
            BranchingProcess(Poisson(0.5), needs_age);
            attributes = [
                clinical_presentation(incubation_period = LogNormal(1.0, 0.3)),
                demographics(),
            ],
            interventions = [Isolation(delay = 1.0, duration = Inf)]
        )
        @test !EpiBranch._has_closed_form_law(by_age)
        @test isfinite(loglikelihood(ChainSizes([1, 2, 1, 3]), by_age))
        @test !EpiBranch._reporting_closed_form_readable(
            [Reporting(delay = 1.0, probability = 0.5, from = :hospitalised_time)],
            NoAttributes()
        )
    end
end
