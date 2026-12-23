struct _OnsetRewriter <: AbstractClinicalTransition end
EpiBranch.produced_states(::_OnsetRewriter) = (:onset,)

using ForwardDiff
using Distributions
using StableRNGs
using EpiBranch: GammaBorel

struct BrokenExactOffspring{E} <: DiscreteUnivariateDistribution
    error::E
end
EpiBranch.chain_size_distribution(d::BrokenExactOffspring) = throw(d.error)

@testset "Likelihood distributions" begin
    @testset "Errors inside exact laws propagate" begin
        for err in (MethodError(logpdf, (nothing, 1)), ArgumentError("invalid exact law"))
            bp = BranchingProcess(BrokenExactOffspring(err))
            for model in (bp, ModelSpec(bp))
                @test_throws typeof(err) chain_size_distribution(model)
                @test_throws typeof(err) loglikelihood(ChainSizes([1, 2]), model; n_runs = 0)
            end
        end
    end
    @testset "n_sim still sets the number of runs, with a deprecation" begin
        bp = BranchingProcess(NegBin(0.8, 0.5), Gamma(2, 1))
        spec = ModelSpec(
            bp; progression = [Reporting(delay = 1.0, probability = 0.5)],
            attributes = clinical_presentation(incubation_period = LogNormal(1.6, 0.5))
        )
        new = loglikelihood(ChainSizes([1, 2, 3]), spec; n_runs = 200, rng = StableRNG(1))
        @test_deprecated loglikelihood(ChainSizes([1, 2, 3]), spec; n_sim = 200, rng = StableRNG(1))
        old = loglikelihood(ChainSizes([1, 2, 3]), spec; n_sim = 200, rng = StableRNG(1))
        @test old == new
    end
    @testset "Fitted reporting probability keeps the exact law" begin
        sizes = [1, 1, 2, 3, 1, 5, 2]
        build(p) = ModelSpec(
            BranchingProcess(NegBin(0.8, 0.5), Gamma(2, 1));
            progression = [Reporting(delay = 1.0, probability = p)],
            attributes = CLINICAL
        )
        @test chain_size_distribution(build(ForwardDiff.Dual(0.5, 1.0))) isa ThinnedChainSize
        exact(p) = sum(logpdf(ThinnedChainSize(GammaBorel(0.5, 0.8), p), n) for n in sizes)
        fd = (exact(0.50001) - exact(0.49999)) / 0.00002
        @test abs(fd) > 0.1
        for f in (
                p -> sum(logpdf(chain_size_distribution(build(p)), n) for n in sizes),
                p -> loglikelihood(ChainSizes(sizes), build(p); n_runs = 0),
            )
            @test f(0.5) ≈ exact(0.5)
            @test ForwardDiff.derivative(f, 0.5) ≈ fd rtol = 1.0e-5
        end
    end
    @testset "offspring_distribution returns the bare offspring" begin
        bp = BranchingProcess(Poisson(1.0))
        d = offspring_distribution(bp)
        @test d isa Poisson
        data = [0, 1, 2, 0, 3, 1, 0]
        @test loglikelihood(d, data) ≈ loglikelihood(OffspringCounts(data), Poisson(1.0))
    end

    @testset "chain_size_distribution — bare model gives the analytical form" begin
        bp = BranchingProcess(Poisson(0.5))
        d = chain_size_distribution(bp)
        @test d isa Borel
        data = [1, 2, 1, 3, 1, 5, 2]
        @test sum(logpdf(d, n) for n in data) ≈
            loglikelihood(ChainSizes(data), Poisson(0.5))

        bp_nb = BranchingProcess(NegBin(0.5, 0.5))
        d_nb = chain_size_distribution(bp_nb)
        @test d_nb isa GammaBorel
    end

    @testset "chain_size_distribution — kwargs trigger the wrapper" begin
        bp = BranchingProcess(Poisson(0.5))
        data = [3, 5, 10, 2]
        seeds = [1, 2, 1, 1]

        d = chain_size_distribution(bp; seeds = seeds)
        @test logpdf(d, data) ≈ loglikelihood(ChainSizes(data; seeds = seeds), Poisson(0.5))

        pc = [1.0, 0.5, 0.0, 0.7]
        d_pc = chain_size_distribution(bp; seeds = seeds, prob_concluded = pc)
        @test logpdf(d_pc, data) ≈
            loglikelihood(
            ChainSizes(data; seeds = seeds), Poisson(0.5);
            prob_concluded = pc
        )

        # With interventions, prob_concluded routes through the
        # simulation-based likelihood.
        clinical = CLINICAL
        iso = Isolation(delay = Exponential(1.0), duration = Inf)
        d_iv = chain_size_distribution(
            ModelSpec(bp; interventions = [iso], attributes = clinical);
            seeds = seeds, prob_concluded = pc, n_runs = 500, rng = StableRNG(1)
        )
        @test isfinite(logpdf(d_iv, data))
    end

    @testset "chain_size_distribution — multi-type model falls back without n_runs" begin
        bp_mt = BranchingProcess(
            [0.4 0.2; 0.1 0.3], R -> Poisson(R), Exponential(5.0)
        )
        data = [1, 2, 4]
        @test chain_size_distribution(bp_mt) isa Distribution
        ll_direct = loglikelihood(ChainSizes(data), bp_mt; rng = StableRNG(1))
        ll_via_distribution = logpdf(
            chain_size_distribution(bp_mt; n_runs = 10_000, rng = StableRNG(1)), data
        )
        @test ll_direct ≈ ll_via_distribution

        # A `ModelSpec` wrapping a multi-type process, with no interventions,
        # takes the same fallback via `has_single_type_law(::ModelSpec)`.
        @test chain_size_distribution(ModelSpec(bp_mt)) isa Distribution
    end

    @testset "chain_size_distribution — Binomial offspring takes the analytical path" begin
        # The hitting-time theorem gives Binomial offspring a
        # chain_size_distribution too, so the bare model now takes the
        # analytical fast path rather than needing simulation.
        bp = BranchingProcess(Binomial(5, 0.3))
        data = [1, 2, 3]
        d = chain_size_distribution(bp)
        @test d isa EpiBranch.HittingTimeChainSize
        @test sum(logpdf(d, n) for n in data) ≈ loglikelihood(ChainSizes(data), Binomial(5, 0.3))

        # Explicit kwargs still force the simulation-based wrapper.
        @test chain_size_distribution(bp; n_runs = 500, rng = StableRNG(1)) isa
            Distribution
        @test isfinite(loglikelihood(ChainSizes(data), bp; n_runs = 500, rng = StableRNG(1)))
    end

    @testset "chain_size_distribution — bare-pgf GeneratingFunctionOffspring falls back" begin
        # A GeneratingFunctionOffspring has a chain_size_distribution
        # method, so has_single_type_law's hasmethod check passes, but calling
        # it on a bare-pgf instance (no stored pmf) throws ArgumentError.
        # The analytical fast path checks for the missing pmf and uses the
        # simulation-based wrapper without constructing the law.
        R, k = 2.5, 0.16
        off = GeneratingFunctionOffspring(s -> EpiBranch._pgf(NegBin(R, k), s), R)
        bp = BranchingProcess(off, Exponential(5.0))
        @test chain_size_distribution(bp) isa EpiBranch._ChainSizeLaw
        @test chain_size_distribution(ModelSpec(bp)) isa EpiBranch._ChainSizeLaw
    end

    @testset "chain_length_distribution" begin
        bp = BranchingProcess(Poisson(0.5))
        d = chain_length_distribution(bp)
        data = [0, 1, 2, 0, 3, 1]
        @test logpdf(d, data) ≈ loglikelihood(ChainLengths(data), Poisson(0.5))

        @testset "Scalar pdf and logpdf" begin
            @test logpdf(d, 2) ≈ logpdf(d, [2])
            @test pdf(d, 2) ≈ exp(logpdf(d, [2]))
            @test sum(pdf(d, k) for k in 0:60) ≈ 1 atol = 1.0e-6
        end

        @testset "Onset-timed Reporting misses asymptomatic cases" begin
            message = "per-case detection does not give a well-defined chain length"
            cp(p) = clinical_presentation(
                incubation_period = Gamma(2.0, 2.0), prob_asymptomatic = p
            )
            onset = [Reporting(probability = 1.0, delay = 1.0)]
            asym = ModelSpec(bp; progression = onset, attributes = cp(0.4))
            @test_throws message loglikelihood(ChainLengths(data), asym)
            @test_throws message chain_length_distribution(asym)
            sympt = ModelSpec(bp; progression = onset, attributes = cp(0.0))
            @test isfinite(loglikelihood(ChainLengths(data), sympt))

            # The symptomatic share must be a fixed number from one presentation.
            @test_throws "needs exactly one" loglikelihood(
                ChainLengths(data), ModelSpec(bp; progression = onset)
            )
            @test_throws "needs exactly one" loglikelihood(
                ChainLengths(data),
                ModelSpec(bp; progression = onset, attributes = (cp(0.0), cp(0.0)))
            )
            @test_throws "fixed prob_asymptomatic" loglikelihood(
                ChainLengths(data),
                ModelSpec(bp; progression = onset, attributes = cp(ind -> 0.0))
            )

            # A terminal step with full reporting is not a reporting fraction.
            terminal = ModelSpec(
                bp;
                progression = [
                    Reporting(probability = 1.0, delay = 1.0, from = :infection),
                    Recovery(delay = 5.0),
                ]
            )
            @test isfinite(
                loglikelihood(
                    ChainLengths(data), terminal; n_runs = 50, rng = StableRNG(1)
                )
            )
        end

        @testset "Reporting requires full detection" begin
            message = "per-case detection does not give a well-defined chain length"
            for probability in (0.0, 0.3, 1.0)
                model = ModelSpec(
                    bp; progression = [Reporting(; delay = 1.0, probability, from = :infection)]
                )
                if probability < 1
                    @test_throws message loglikelihood(ChainLengths(data), model)
                    @test_throws message chain_length_distribution(model)
                    @test_throws message EpiBranch._ChainLengthLaw(model, (;))
                    fallback = ModelSpec(
                        BranchingProcess(Binomial(2, 0.2));
                        progression = model.progression
                    )
                    @test_throws message loglikelihood(
                        ChainLengths(data), fallback; n_runs = 5, rng = StableRNG(42)
                    )
                else
                    @test loglikelihood(ChainLengths(data), model) ≈ logpdf(d, data)
                    reported = chain_length_distribution(model)
                    @test logpdf(reported, data) ≈ logpdf(d, data)
                    states = simulate(model, 5; rng = StableRNG(42))
                    @test rand(StableRNG(42), reported, 5) ==
                        [maximum(chain_statistics(s).length) for s in states]
                end
            end
        end
    end

    @testset "chain_size_distribution — Reporting step" begin
        data = [1, 2, 1, 3, 1]
        obs = ModelSpec(
            BranchingProcess(Poisson(0.5));
            progression = [Reporting(delay = Dirac(0.0), probability = 0.7, from = :infection)]
        )
        d = chain_size_distribution(obs; n_runs = 0)
        # n_runs=0 forces the wrapper path; logpdf should still match the
        # analytical loglikelihood with no kwargs since there are no
        # interventions.
        @test logpdf(d, data) ≈ loglikelihood(ChainSizes(data), obs)
    end

    @testset "chain_size_distribution — whole-chain detection" begin
        data = [1, 2, 1, 3, 1]
        obs = ModelSpec(BranchingProcess(Poisson(0.5)); observation = ChainDetection(0.4))
        d = chain_size_distribution(obs; n_runs = 0)
        @test logpdf(d, data) ≈ loglikelihood(ChainSizes(data), obs)
    end

    @testset "prob_concluded keeps the model's observation" begin
        # With every cluster marked concluded, the mixture must reduce to
        # the plain closed form under the observation, not to the bare
        # offspring law with no observation applied.
        bp = BranchingProcess(NegBin(0.6, 0.5))
        data = [2, 3, 7]
        pc = fill(1.0, length(data))
        specs = (
            ModelSpec(bp; observation = MinimumSize(2)),
            ModelSpec(bp; observation = ChainDetection(0.4)),
            ModelSpec(bp; progression = [Reporting(delay = Dirac(0.0), probability = 0.5, from = :infection)]),
        )
        for spec in specs
            closed_form = sum(logpdf(chain_size_distribution(spec), n) for n in data)
            d_pc = chain_size_distribution(spec; prob_concluded = pc)
            @test logpdf(d_pc, data) ≈ closed_form
        end
    end

    @testset "chain_size_distribution — callable Reporting probability falls back to simulation" begin
        # A callable `Reporting` probability has no scalar for the analytical
        # fast path to read, so it must fall through to the simulation-based
        # wrapper instead of throwing, as `loglikelihood` already does.
        model = ModelSpec(
            BranchingProcess(NegBin(1.5, 0.5));
            progression = [
                Reporting(
                    delay = Dirac(0.0), probability = (rng, ind) -> 0.5,
                    from = ind -> ind.infection_time
                ),
            ]
        )
        @test chain_size_distribution(model) isa EpiBranch._ChainSizeLaw
    end

    @testset "Multiple Reporting steps fall back to simulation" begin
        model = ModelSpec(
            BranchingProcess(Poisson(0.5));
            progression = [
                Reporting(delay = 0.0, probability = p, from = :infection)
                    for p in (0.5, 0.7)
            ]
        )
        @test chain_size_distribution(model) isa EpiBranch._ChainSizeLaw
        data = [1, 2, 3]
        ll = loglikelihood(ChainSizes(data), model; n_runs = 500, rng = StableRNG(1))
        @test isfinite(ll)
        @test logpdf(
            chain_size_distribution(model; n_runs = 500, rng = StableRNG(1)), data
        ) ≈ ll
    end

    @testset "chain_size_distribution — Reporting thins by the share of cases that reach `from`" begin
        proc = BranchingProcess(NegBin(0.8, 0.5), LogNormal(1.6, 0.5))
        clinical(pa) = clinical_presentation(
            incubation_period = LogNormal(1.5, 0.5), prob_asymptomatic = pa
        )
        base = chain_size_distribution(proc)
        # From onset, asymptomatic cases are never reported.
        d = chain_size_distribution(
            ModelSpec(
                proc; progression = [Reporting(delay = 0.0, probability = 0.8)],
                attributes = clinical(0.5)
            )
        )
        @test d isa EpiBranch.ThinnedChainSize
        @test d.detection_prob ≈ 0.4
        # From infection, every case can be reported.
        d_inf = chain_size_distribution(
            ModelSpec(
                proc;
                progression = [Reporting(delay = 0.0, probability = 0.8, from = :infection)],
                attributes = clinical(0.5)
            )
        )
        @test d_inf.detection_prob ≈ 0.8
        # Probability 1 from onset with asymptomatic cases is still thinned.
        d_one = chain_size_distribution(
            ModelSpec(
                proc; progression = [Reporting(delay = 0.0, probability = 1.0)],
                attributes = clinical(0.5)
            )
        )
        @test d_one isa EpiBranch.ThinnedChainSize
        @test loglikelihood(
            ChainSizes([1, 2, 3]), ModelSpec(
                proc; progression = [Reporting(delay = 0.0, probability = 1.0)],
                attributes = clinical(0.0)
            )
        ) ≈ sum(logpdf(base, n) for n in [1, 2, 3])
        # An outcome step censors reports, which the closed form does not model.
        d_out = chain_size_distribution(
            ModelSpec(
                proc;
                progression = [
                    Reporting(delay = 0.0, probability = 1.0),
                    Death(delay = LogNormal(2.0, 0.4), probability = 0.5),
                ],
                attributes = clinical(0.0)
            )
        )
        @test !(d_out isa EpiBranch.ThinnedChainSize)
        @test !(d_out isa EpiBranch.GammaBorel)
        # A step that rewrites the onset time overrides the asymptomatic share.
        @test_throws ArgumentError EpiBranch._effective_reporting_probability(
            [Transition(:onset; delay = 1.0), Reporting(delay = 0.0)],
            clinical(0.5)
        )
        # A step of another type that declares it produces the onset is refused too.
        @test_throws ArgumentError EpiBranch._effective_reporting_probability(
            [_OnsetRewriter(), Reporting(delay = 0.0)], clinical(0.5)
        )
        # An onset the closed form cannot read is refused rather than misread.
        cp = clinical(0.5)
        refused = [
            # nothing records the onset the step reports from
            (),
            # a per-case asymptomatic share
            clinical_presentation(
                incubation_period = LogNormal(1.6, 0.5), prob_asymptomatic = (rng, ind) -> 0.2
            ),
            # a builder of its own that records an onset
            EpiBranch.attributes(ModelSpec(proc; attributes = [cp, (rng, ind) -> (ind.state[:onset_time] = 1.0)])),
            # one that runs before clinical_presentation and fails on a probe
            EpiBranch.attributes(ModelSpec(proc; attributes = [(rng, ind) -> ind.state[:missing], cp])),
            # two onset laws
            EpiBranch.attributes(ModelSpec(proc; attributes = [cp, cp])),
        ]
        for attrs in refused
            @test_throws ArgumentError EpiBranch._effective_reporting_probability(
                [Reporting(delay = 0.0, probability = 0.7)], attrs
            )
        end
        @test_throws ArgumentError(
            "The closed form supports a Reporting step from infection or onset, not from `:recovery`"
        ) EpiBranch._infection_to(:recovery, ())
        @test_throws ArgumentError(
            "The closed form supports a Reporting step from infection or onset, not from a function"
        ) EpiBranch._infection_to(ind -> ind.infection_time, ())
    end

    @testset "rand draws chain sizes from the underlying model" begin
        bp = BranchingProcess(Poisson(0.5), Exponential(5.0))
        d = chain_size_distribution(bp)
        samples = rand(StableRNG(7), d, 50)
        @test length(samples) == 50
        @test all(s -> s >= 1, samples)
    end

    @testset "rand sums multi-seed clusters rather than dropping chains" begin
        bp = BranchingProcess(Poisson(0.5), Exponential(5.0))
        # Three seeds per cluster: each draw is the total infected across
        # all three seed chains, so every cluster size is at least 3.
        d = chain_size_distribution(bp; n_initial = 3)
        samples = rand(StableRNG(7), d, 50)
        @test length(samples) == 50
        @test all(s -> s >= 3, samples)

        # Chain length aggregates with `maximum`, so deeper seed chains
        # are not lost.
        dl = chain_length_distribution(bp; n_initial = 3)
        lengths = rand(StableRNG(7), dl, 50)
        @test length(lengths) == 50
        @test all(l -> l >= 0, lengths)
    end

    @testset "rand draws reported cluster sizes rather than total infected" begin
        # Offspring mean 0.5 gives a full outbreak size that averages
        # 1 / (1 - 0.5) = 2; with only 10% of cases reported, the observed
        # cluster sizes `logpdf` scores are thinned well below that, and
        # never drop to 0 (an unreported cluster is redrawn rather than kept).
        spec = ModelSpec(
            BranchingProcess(Poisson(0.5));
            progression = [Reporting(probability = 0.1, delay = 0.0, from = :infection)]
        )
        d = chain_size_distribution(spec; seeds = ones(Int, 500))
        samples = rand(StableRNG(1), d, 500)
        @test length(samples) == 500
        @test all(s -> s >= 1, samples)
        @test mean(samples) < 1.5
    end

    @testset "rand raises rather than redrawing forever when no cluster is ever observed" begin
        # Every case goes unreported, so `vals` is always empty and the
        # loop would otherwise redraw forever; it must raise instead.
        # `seeds` routes this through the simulation-based wrapper rather
        # than the analytical fast path.
        spec = ModelSpec(
            BranchingProcess(Poisson(0.5));
            progression = [Reporting(probability = 0.0, delay = 0.0, from = :infection)]
        )
        d = chain_size_distribution(spec; seeds = [1])
        @test_throws ErrorException rand(StableRNG(1), d, 1)
    end

    @testset "rand bounds total attempts by max_attempts when a condition is set" begin
        # A `condition` that can never hold, on a model where every cluster
        # also goes unreported, exercises both the redraw-for-observed-size
        # loop and the condition check at once. The error must report the
        # caller's own `max_attempts` rather than a fixed, larger cap, so
        # that a restrictive condition cannot multiply the two into far more
        # attempts than the caller asked for.
        spec = ModelSpec(
            BranchingProcess(Poisson(0.5));
            progression = [Reporting(probability = 0.0, delay = 0.0, from = :infection)]
        )
        d = chain_size_distribution(spec; seeds = [1], condition = 0:0, max_attempts = 5)
        err = try
            rand(StableRNG(1), d, 1)
            nothing
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("5 attempts", err.msg)
    end

    @testset "rand drops a kwarg simulate does not accept" begin
        # `n_runs` is a documented likelihood keyword, accepted by the
        # constructor for `logpdf`, but `simulate` itself has no such
        # keyword; `rand` must not forward it.
        bp = BranchingProcess(Poisson(0.8))
        @test length(rand(StableRNG(1), chain_size_distribution(bp; n_runs = 5), 2)) == 2
        @test length(rand(StableRNG(1), chain_length_distribution(bp; n_runs = 5), 2)) == 2
    end

    @testset "logpdf drops a kwarg only rand's simulation accepts" begin
        # `condition`, `max_attempts` and `initial_cases` steer `rand`'s
        # single-outbreak draw; `logpdf`'s simulation is batched and
        # data-driven and has no such keywords. It must not forward them —
        # a kwarg that makes `rand` work must not make `logpdf` throw.
        bp = BranchingProcess(Poisson(0.5))
        d = chain_size_distribution(
            bp; condition = 1:10, max_attempts = 5, initial_cases = [1, 2]
        )
        @test logpdf(d, [2, 3]) isa Real

        dl = chain_length_distribution(bp; initial_cases = [1, 2], parallel = false)
        @test logpdf(dl, [0, 1]) isa Real
    end

    @testset "a kwarg neither rand nor logpdf accepts is refused at construction" begin
        # A typo such as `n_run` for `n_runs` is not in either callee's
        # accepted-keyword list, so neither side's filtering would catch it;
        # construction must refuse it up front instead.
        bp = BranchingProcess(Poisson(0.5))
        @test_throws ArgumentError chain_size_distribution(bp; n_sims = 50)
        @test_throws ArgumentError chain_length_distribution(bp; n_sims = 50)
    end

    @testset "coverage matrix: every cell is a Distribution or a clear ArgumentError" begin
        # Locks the model × data-type matrix so a gap can't silently
        # reopen: each entry point either returns something usable with
        # Turing's `~` (a `Distribution`) or refuses with a user-facing
        # `ArgumentError`. No bare `MethodError`s, no developer-only hints.
        bp = BranchingProcess(Poisson(0.5))
        bp_obs = ModelSpec(
            BranchingProcess(Poisson(0.5));
            progression = [Reporting(delay = Dirac(0.0), probability = 0.6, from = :infection)]
        )
        bp_cm = BranchingProcess(ClusterMixed(Poisson, Gamma(2.0, 0.4)))
        bp_mt = BranchingProcess(
            [1.0 0.5; 0.5 1.0],
            R -> NegBin(R, 0.16), LogNormal(1.6, 0.5)
        )

        @testset "chain_size_distribution" begin
            @test chain_size_distribution(bp) isa Distribution
            @test chain_size_distribution(bp_obs) isa Distribution
            @test chain_size_distribution(bp_cm) isa Distribution
            # A multi-type model has no closed-form chain-size law; this
            # falls back to the simulation-based wrapper rather than
            # erroring, as `loglikelihood(ChainSizes, ...)` already does.
            @test chain_size_distribution(bp_mt) isa Distribution
        end

        @testset "chain_length_distribution" begin
            @test chain_length_distribution(bp) isa Distribution
            # per-case reporting has no well-defined chain length.
            @test_throws ArgumentError chain_length_distribution(bp_obs)
        end

        @testset "offspring_distribution" begin
            @test offspring_distribution(bp) isa Distribution
            @test_throws ArgumentError offspring_distribution(bp_cm)
            @test_throws ArgumentError offspring_distribution(bp_mt)
        end
    end
end

# A reporting step and an onset builder of the user's own, recognised by the
# `reporting_probability` and `onset_law` traits rather than by type.
struct TestingReport <: EpiBranch.AbstractClinicalTransition
    rate::Float64
end
EpiBranch.offspring_law_unchanged(::TestingReport) = true
EpiBranch.reporting_probability(t::TestingReport) = t.rate
EpiBranch.reporting_from(::TestingReport) = :infection

struct OwnOnset
    inner::Any
end
(o::OwnOnset)(rng, ind) = o.inner(rng, ind)
EpiBranch.onset_law(o::OwnOnset) = EpiBranch.onset_law(o.inner)
EpiBranch.offspring_law_unchanged(::OwnOnset) = true

@testset "closed forms recognise reporting and onset by trait" begin
    proc = BranchingProcess(NegBin(0.8, 0.5), LogNormal(1.6, 0.5))
    own_inc = LogNormal(1.5, 0.5)
    inner = clinical_presentation(incubation_period = own_inc, prob_asymptomatic = 0.5)

    d = chain_size_distribution(ModelSpec(proc; progression = [TestingReport(0.6)]))
    @test d isa EpiBranch.ThinnedChainSize
    @test d.detection_prob ≈ 0.6

    # From onset, the share that reaches onset comes from `onset_law`.
    class = ModelSpec(
        proc; progression = [Reporting(delay = 0.0, probability = 0.8)],
        attributes = OwnOnset(inner)
    )
    @test chain_size_distribution(class).detection_prob ≈ 0.4

    # Isolation's analytic effect reads the incubation period the same way.
    iso = Isolation(delay = Exponential(1.0), duration = Inf)
    builtin = ModelSpec(proc; interventions = [iso], attributes = inner)
    own = ModelSpec(proc; interventions = [iso], attributes = OwnOnset(inner))
    off = NegBin(0.8, 0.5)
    eff(spec) = EpiBranch.analytic_offspring_effect(iso, off, spec)
    @test eff(own).mean ≈ eff(builtin).mean
    @test eff(own).pgf(0.3) ≈ eff(builtin).pgf(0.3)

    # Two onset laws are ambiguous.
    @test_throws ArgumentError EpiBranch.analytic_offspring_effect(
        iso, off, ModelSpec(proc; interventions = [iso], attributes = (inner, OwnOnset(inner)))
    )
end

@testset "Chain-size and chain-length laws after closed-form interventions" begin
    iso_spec(R = 0.8) = ModelSpec(
        BranchingProcess(NegBin(R, 0.5), Gamma(2.0, 2.0));
        attributes = clinical_presentation(incubation_period = LogNormal(1.0, 0.3)),
        interventions = [Isolation(delay = 1.0, duration = Inf)],
    )
    spec = iso_spec()
    sizes = [1, 1, 2, 1, 4, 1, 3, 1, 1, 7]

    @testset "Isolation gives an exact chain-size law that matches simulation" begin
        d = chain_size_distribution(spec)
        @test d isa EpiBranch.HittingTimeChainSize
        @test loglikelihood(ChainSizes(sizes), spec) ≈ sum(logpdf(d, x) for x in sizes)
        @test loglikelihood(ChainSizes(sizes), spec) == loglikelihood(ChainSizes(sizes), spec)

        states = simulate(spec, 40_000; rng = StableRNG(1), max_cases = 5_000)
        simulated = [chain_statistics(s).size[1] for s in states]
        for k in 1:5
            @test exp(logpdf(d, k)) ≈ mean(simulated .== k) atol = 0.01
        end
        lengths = [maximum(chain_statistics(s).length) for s in states]
        for k in 0:2
            @test exp(loglikelihood(ChainLengths([k]), spec)) ≈ mean(lengths .== k) atol = 0.01
        end
    end

    @testset "The likelihood has a gradient" begin
        f(R) = loglikelihood(ChainSizes(sizes), iso_spec(R))
        g(R) = loglikelihood(ChainLengths([0, 0, 1, 2, 0]), iso_spec(R))
        for h in (f, g)
            fd = (h(0.8 + 1.0e-5) - h(0.8 - 1.0e-5)) / 2.0e-5
            @test ForwardDiff.derivative(h, 0.8) ≈ fd rtol = 1.0e-4
        end
    end

    @testset "A stopping keyword makes an intervention model simulate" begin
        exact = loglikelihood(ChainSizes(sizes), spec)
        capped(seed) = loglikelihood(
            ChainSizes(sizes), spec; max_cases = 5, n_runs = 200, rng = StableRNG(seed)
        )
        @test capped(1) != capped(2)
        @test capped(1) != exact
        # The unreached exact tail P(X >= 5) is read as censoring, not as P(X = 5).
        @test loglikelihood(ChainSizes([5, 5]), spec; max_cases = 5, n_runs = 2_000, rng = StableRNG(1)) >
            2 * logpdf(chain_size_distribution(spec), 5)
        @test loglikelihood(ChainLengths([0, 1]), spec; max_generations = 5, n_runs = 200, rng = StableRNG(1)) !=
            loglikelihood(ChainLengths([0, 1]), spec)
    end

    @testset "An intervention without a closed form still simulates" begin
        traced = ModelSpec(
            BranchingProcess(NegBin(0.8, 0.5), Gamma(2.0, 2.0));
            attributes = clinical_presentation(incubation_period = LogNormal(1.0, 0.3)),
            interventions = [
                Isolation(delay = 1.0, duration = Inf),
                ContactTracing(probability = 0.5, delay = 1.0, action = Quarantine(duration = Inf)),
            ],
        )
        @test chain_size_distribution(traced) isa Distribution
        @test !(chain_size_distribution(traced) isa EpiBranch.HittingTimeChainSize)
        @test isfinite(loglikelihood(ChainSizes(sizes), traced; n_runs = 200, rng = StableRNG(1)))
    end

    @testset "MassVaccination thins any offspring law" begin
        keep = 1 - 0.8 * 0.6
        mv(; coverage = 0.8, efficacy = 0.6) = MassVaccination(
            leaky_efficacy = efficacy, eligibility_time = -100.0, coverage = coverage
        )
        # Thinning Binomial(n, p) by `keep` gives Binomial(n, p * keep).
        spec_b = ModelSpec(BranchingProcess(Binomial(5, 0.15)); interventions = [mv()])
        ref = chain_size_distribution(Binomial(5, 0.15 * keep))
        d = chain_size_distribution(spec_b)
        for x in 1:12
            @test logpdf(d, x) ≈ logpdf(ref, x)
        end
        @test reproduction_number(spec_b) ≈ 5 * 0.15 * keep

        # The same thinning of a Poisson through the generating function.
        thinned = EpiBranch._thinned_offspring(Poisson(1.2), f -> f(0.5))
        @test [pdf(thinned, k) for k in 0:10] ≈ pdf.(Poisson(0.6), 0:10)
        @test loglikelihood(ChainLengths([0, 1, 2, 0]), thinned) ≈
            loglikelihood(ChainLengths([0, 1, 2, 0]), Poisson(0.6))

        # A distribution for coverage or efficacy enters through its mean.
        for spec_d in (
                ModelSpec(BranchingProcess(Binomial(5, 0.15)); interventions = [mv(coverage = Beta(8, 2))]),
                ModelSpec(BranchingProcess(Binomial(5, 0.15)); interventions = [mv(efficacy = Beta(3, 2))]),
            )
            @test loglikelihood(ChainSizes(sizes), spec_d) ≈ loglikelihood(
                ChainSizes(sizes),
                ModelSpec(BranchingProcess(Binomial(5, 0.15)); interventions = [mv()])
            )
        end

        # A rollout still under way has no closed form and is simulated.
        late = ModelSpec(
            BranchingProcess(Binomial(5, 0.15));
            interventions = [MassVaccination(leaky_efficacy = 0.6, eligibility_time = 30.0)]
        )
        @test !(chain_size_distribution(late) isa EpiBranch.HittingTimeChainSize)
    end
end
