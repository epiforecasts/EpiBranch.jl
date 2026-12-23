using ForwardDiff

# A `Reporting` progression step that reports each case with probability `p`,
# `delay` days after infection.
_rep(p, delay = Dirac(0.0)) = [Reporting(; delay, probability = p, from = :infection)]

@testset "Analytical" begin
    @testset "Extinction probability" begin
        @testset "Subcritical always extinct" begin
            @test extinction_probability(0.5, 0.1) == 1.0
            @test extinction_probability(0.99, 1.0) == 1.0
            @test extinction_probability(1.0, 0.5) == 1.0
        end

        @testset "Supercritical extinction < 1" begin
            q = extinction_probability(2.0, 0.5)
            @test 0.0 < q < 1.0
        end

        @testset "Known value: R=2, k=1 (Geometric)" begin
            # For Geometric offspring (k=1, mean=R), extinction prob = 1/R
            q = extinction_probability(2.0, 1.0)
            @test q ≈ 0.5 atol = 1.0e-8
        end

        @testset "Higher R → lower extinction" begin
            q1 = extinction_probability(1.5, 0.5)
            q2 = extinction_probability(3.0, 0.5)
            @test q1 > q2
        end

        @testset "Higher k → lower extinction (for same R)" begin
            # More dispersion (lower k) → higher extinction probability
            q_low_k = extinction_probability(2.0, 0.1)
            q_high_k = extinction_probability(2.0, 10.0)
            @test q_low_k > q_high_k
        end

        @testset "Poisson offspring" begin
            q = extinction_probability(Poisson(0.5))
            @test q == 1.0

            q = extinction_probability(Poisson(2.0))
            @test 0.0 < q < 1.0

            # Known: for Poisson(λ), extinction prob is the solution to q = exp(λ(q-1))
            # For λ=2: q ≈ 0.2032
            @test q ≈ 0.2032 atol = 0.001
        end

        @testset "NegativeBinomial distribution method" begin
            d = NegBin(2.5, 0.16)
            q = extinction_probability(d)
            q2 = extinction_probability(2.5, 0.16)
            @test q ≈ q2
        end

        @testset "Discrete offspring with no dedicated method" begin
            # DiscreteNonParametric has no Poisson/NegativeBinomial-specific
            # method, so this exercises the generic Newton's-method fallback.
            d = DiscreteNonParametric([0, 1, 4], [0.4, 0.3, 0.3])  # mean 1.5
            q = extinction_probability(d)
            @test 0.0 < q < 1.0
            # The extinction probability solves q = G(q) for the law's own pgf.
            @test 0.4 + 0.3 * q + 0.3 * q^4 ≈ q atol = 1.0e-8

            subcritical = DiscreteNonParametric([0, 1], [0.6, 0.4])
            @test extinction_probability(subcritical) == 1.0

            # A chain-size law is not itself an offspring law.
            @test_throws r"already one" extinction_probability(Borel(0.5))
        end

        @testset "Delegates through Observed" begin
            # `extinction_probability` goes via `single_type_offspring`, which
            # must delegate through observation wrappers because the wrapper
            # has no `offspring` field.
            bp = BranchingProcess(NegBin(0.5, 0.5))
            obs_model = ModelSpec(
                BranchingProcess(NegBin(0.5, 0.5));
                progression = _rep(0.7)
            )
            @test extinction_probability(obs_model) == extinction_probability(bp)
        end
    end

    @testset "Epidemic probability" begin
        @test epidemic_probability(0.5, 0.5) == 0.0
        @test epidemic_probability(2.0, 1.0) ≈ 0.5 atol = 1.0e-8
    end

    @testset "Borel distribution" begin
        @testset "Construction" begin
            d = Borel(0.5)
            @test d.μ == 0.5
            @test_throws ArgumentError Borel(-0.1)
            @test Borel(0.0).μ == 0.0
            # Supercritical allowed: PMF valid pointwise, used inside quadrature
            d_super = Borel(1.5)
            @test d_super.μ == 1.5
            @test isfinite(logpdf(d_super, 2))
        end

        @testset "PMF sums to ≈ 1" begin
            d = Borel(0.5)
            total = sum(pdf(d, n) for n in 1:100)
            @test total ≈ 1.0 atol = 1.0e-6
        end

        @testset "Mean" begin
            d = Borel(0.5)
            @test mean(d) ≈ 2.0 atol = 1.0e-10  # 1/(1-μ)
        end

        @testset "Borel(1.0) has infinite mean" begin
            d = Borel(1.0)
            @test mean(d) == Inf
        end

        @testset "rand throws on supercritical" begin
            # Sampling must throw rather than return a truncated sample for a
            # distribution whose total mass is < 1.
            @test_throws ArgumentError rand(Borel(1.5))
            @test_throws ArgumentError rand(Borel(1.0))
        end

        @testset "ChainSizes size table" begin
            data = ChainSizes([1, 2, 1, 3, 2, 1]; seeds = [1, 1, 1, 2, 1, 1])
            pairs = collect(zip(data.table_sizes, data.table_seeds, data.table_counts))
            @test sort(pairs) == [(1, 1, 3), (2, 1, 2), (3, 2, 1)]
            @test sum(data.table_counts) == length(data.data)
            d = NegBin(0.7, 0.5)
            direct = sum(
                EpiBranch._chain_size_logpdf(chain_size_distribution(d), x, s)
                    for (x, s) in zip(data.data, data.seeds)
            )
            @test loglikelihood(data, d) ≈ direct
        end

        @testset "Poisson with mean 0" begin
            @test loglikelihood(ChainSizes([1, 1, 1]), Poisson(0.0)) == 0.0
            @test loglikelihood(ChainSizes([1, 1, 1]), NegativeBinomial(0.5, 1.0)) == 0.0
            @test loglikelihood(ChainSizes([1, 2]), Poisson(0.0)) == -Inf
            @test loglikelihood(ChainSizes([2, 2]; seeds = [2, 2]), Poisson(0.0)) == 0.0
        end
    end

    @testset "GammaBorel distribution" begin
        @testset "Construction" begin
            d = GammaBorel(0.5, 0.8)
            @test d.k == 0.5
            @test d.R == 0.8
            @test_throws ArgumentError GammaBorel(-1.0, 0.5)
            @test_throws ArgumentError GammaBorel(0.5, -0.5)

            # R == 0 is the degenerate "no onward transmission" boundary,
            # reached when k swamps R in floating point (see the extreme
            # dispersion regression tests below).
            d_degenerate = GammaBorel(0.5, 0.0)
            @test d_degenerate.R == 0.0
            @test pdf(d_degenerate, 1) == 1.0
            @test pdf(d_degenerate, 2) == 0.0
        end

        @testset "PMF sums to ≈ 1 for subcritical" begin
            d = GammaBorel(0.5, 0.8)
            total = sum(pdf(d, n) for n in 1:500)
            @test total ≈ 1.0 atol = 1.0e-2
        end

        @testset "Supercritical allowed in logpdf, rejected in rand" begin
            # A supercritical GammaBorel is needed for quadrature integrands
            # that cross R=1, so logpdf stays defined, but rand would
            # truncate at chain size 10_000 and must throw.
            d_super = GammaBorel(0.5, 1.5)
            @test isfinite(logpdf(d_super, 3))
            @test_throws ArgumentError rand(d_super)
        end

        @testset "Mean depends only on R" begin
            # Expected total progeny is 1/(1-R) for any subcritical
            # offspring family, infinite once R ≥ 1.
            @test mean(GammaBorel(0.5, 0.8)) ≈ 1 / (1 - 0.8)
            @test mean(GammaBorel(0.5, 1.5)) == Inf
        end
    end

    @testset "PoissonGammaChainSize" begin
        @testset "rand throws for all parameters" begin
            # The law is defective for every R: the Gamma rate always
            # places mass above 1, so finite-chain sampling is ill-defined
            # (consistent with the infinite mean). logpdf stays defined.
            @test_throws ArgumentError rand(PoissonGammaChainSize(0.5, 0.3))
            d_super = PoissonGammaChainSize(0.5, 1.5)
            @test isfinite(logpdf(d_super, 2))
            @test_throws ArgumentError rand(d_super)
        end

        @testset "Mean is infinite for all parameters" begin
            # The Gamma rate always places density at/above 1, where the
            # conditional chain size 1/(1-λ) diverges.
            @test mean(PoissonGammaChainSize(0.5, 0.8)) == Inf
            @test mean(PoissonGammaChainSize(2.0, 0.3)) == Inf
        end
    end

    @testset "Chain size distribution" begin
        @testset "Poisson offspring → Borel" begin
            d = chain_size_distribution(Poisson(0.5))
            @test d isa Borel
            @test d.μ == 0.5
        end

        @testset "NegBin offspring → GammaBorel" begin
            d = chain_size_distribution(NegBin(0.8, 0.5))
            @test d isa GammaBorel
        end

        @testset "Discrete offspring with no dedicated method → HittingTimeChainSize" begin
            nb = NegBin(0.8, 0.5)
            d = chain_size_distribution(nb)

            # Reached through the hitting-time theorem rather than GammaBorel's
            # own closed form, built from nb's own pmf via a
            # GeneratingFunctionOffspring and via a plain DiscreteNonParametric,
            # both of which must match it exactly.
            via_gfo = chain_size_distribution(
                GeneratingFunctionOffspring([pdf(nb, k) for k in 0:200])
            )
            @test via_gfo isa EpiBranch.HittingTimeChainSize
            for n in 1:8
                @test pdf(via_gfo, n) ≈ pdf(d, n) atol = 1.0e-8
            end

            dnp = DiscreteNonParametric([0, 1, 2], [0.5, 0.3, 0.2])  # mean 0.7
            via_dnp = chain_size_distribution(dnp)
            @test via_dnp isa EpiBranch.HittingTimeChainSize
            # Chain size 1 is exactly "no secondary cases".
            @test pdf(via_dnp, 1) ≈ pdf(dnp, 0)
            # Subcritical mean matches the universal 1/(1-R) total-progeny formula.
            @test mean(via_dnp) ≈ 1.0 / (1.0 - mean(dnp))

            # A chain-size law is not itself an offspring law.
            @test_throws r"already one" chain_size_distribution(Borel(0.5))
        end
    end

    @testset "A user-written ChainSizeLaw inherits the defaults" begin
        # Only `logpdf` is defined: `pdf`, the support, `cdf` and `logccdf`
        # come from `ChainSizeLaw`.
        @eval struct GeometricSizeLaw <: EpiBranch.ChainSizeLaw end
        @eval Distributions.logpdf(::GeometricSizeLaw, n::Integer) =
            n >= 1 ? n * log(0.5) : -Inf
        d = GeometricSizeLaw()
        @test pdf(d, 3) ≈ 0.125
        @test minimum(d) == 1
        @test maximum(d) == Inf
        @test insupport(d, 1)
        @test !insupport(d, 0)
        @test cdf(d, 3) ≈ 0.5 + 0.25 + 0.125
        @test cdf(d, 0) == 0.0
        @test cdf(d, 3.5) ≈ cdf(d, 3)
        @test logccdf(d, 3) ≈ log(1 - cdf(d, 3))
    end

    @testset "cdf of chain-size distributions" begin
        # Each needs its own `cdf`/`cdf(d, ::Integer)` method:
        # Distributions.jl's discrete fallback calls itself until the stack
        # overflows.
        @testset "Borel" begin
            d = Borel(0.5)
            @test cdf(d, 3) ≈ sum(pdf(d, n) for n in 1:3)
            @test cdf(d, 3) + ccdf(d, 3) ≈ 1.0
            @test cdf(d, 0) == 0.0
            @test logccdf(d, 3) ≈ log(ccdf(d, 3))
        end

        @testset "GammaBorel (the issue's reproduction)" begin
            d = chain_size_distribution(NegBin(0.8, 0.5))
            @test cdf(d, 3) ≈ sum(pdf(d, n) for n in 1:3)
            @test cdf(d, 3) + ccdf(d, 3) ≈ 1.0
            @test logccdf(d, 3) ≈ log(ccdf(d, 3))
        end

        @testset "PoissonGammaChainSize" begin
            d = PoissonGammaChainSize(0.5, 0.8)
            @test cdf(d, 5) ≈ sum(pdf(d, n) for n in 1:5)
            @test cdf(d, 5) + ccdf(d, 5) ≈ 1.0
            @test logccdf(d, 5) ≈ log(ccdf(d, 5))
        end

        @testset "HittingTimeChainSize" begin
            d = chain_size_distribution(DiscreteNonParametric([0, 1, 2], [0.5, 0.3, 0.2]))
            @test cdf(d, 5) ≈ sum(pdf(d, n) for n in 1:5)
            @test cdf(d, 5) + ccdf(d, 5) ≈ 1.0
            @test logccdf(d, 5) ≈ log(ccdf(d, 5))

            # cdf/logccdf/rand must share one hitting-time coefficient
            # build-up across terms, not restart it for each pdf(d, n), so a
            # walk of a few hundred terms stays practical.
            @test cdf(d, 150) ≈ sum(pdf(d, n) for n in 1:150)
            rng = StableRNG(1)
            @test rand(rng, d) isa Integer
        end

        @testset "IndexChainSize" begin
            d = IndexChainSize(Poisson(0.4), NegBin(0.6, 0.5))
            @test cdf(d, 5) ≈ sum(pdf(d, n) for n in 1:5)
            @test cdf(d, 5) + ccdf(d, 5) ≈ 1.0
            @test logccdf(d, 5) ≈ log(ccdf(d, 5))
        end

        @testset "TruncatedChainSize" begin
            base = chain_size_distribution(NegBin(0.8, 0.5))
            d = observe(base, MinimumSize(2))
            @test cdf(d, 1) == 0.0  # below min_size has no mass
            @test cdf(d, 5) ≈ sum(pdf(d, n) for n in 2:5)
            @test cdf(d, 5) + ccdf(d, 5) ≈ 1.0
            @test logccdf(d, 5) ≈ log(ccdf(d, 5))
        end

        @testset "ChainSizeMixture" begin
            cm = ClusterMixed(R -> NegBin(R, 0.5), Gamma(2.0, 0.3))
            d = chain_size_distribution(cm)
            @test d isa ChainSizeMixture
            @test cdf(d, 5) ≈ sum(pdf(d, n) for n in 1:5)
            @test cdf(d, 5) + ccdf(d, 5) ≈ 1.0
            @test logccdf(d, 5) ≈ log(ccdf(d, 5))
        end

        @testset "ThinnedChainSize" begin
            base = chain_size_distribution(NegBin(0.8, 0.5))
            d = ThinnedChainSize(base, 0.7)
            @test cdf(d, 5) ≈ sum(pdf(d, n) for n in 1:5)
            @test cdf(d, 5) + ccdf(d, 5) ≈ 1.0
            @test logccdf(d, 5) ≈ log(ccdf(d, 5))

            # A ThinnedChainSize is itself a chain-size law rather than an
            # offspring distribution, so loglikelihood(::ChainSizes,
            # ::ThinnedChainSize) must not fall through to the generic
            # offspring-distribution method.
            data = ChainSizes([1, 1, 2, 5])
            ll = loglikelihood(data, d)
            @test ll ≈ sum(logpdf(d, n) for n in data.data)
        end

        @testset "DetectedChainSize" begin
            base = chain_size_distribution(NegBin(0.5, 0.3))
            q = 0.3
            d = observe(base, ChainDetection(q))
            @test d isa DetectedChainSize

            # Reproduced directly from the issue: P(n) r(n) / Σ_m P(m) r(m),
            # with r(n) = 1 - (1 - q)^n.
            unnormalised = n -> pdf(base, n) * (1 - (1 - q)^n)
            manual = unnormalised(3) / sum(unnormalised, 1:10_000)
            @test pdf(d, 3) ≈ manual atol = 1.0e-8

            @test cdf(d, 5) ≈ sum(pdf(d, n) for n in 1:5)
            @test cdf(d, 5) + ccdf(d, 5) ≈ 1.0
            @test logccdf(d, 5) ≈ log(ccdf(d, 5))
            @test sum(pdf(d, n) for n in 1:10_000) ≈ 1.0 atol = 1.0e-6

            # q = 1 records every chain, so it is the unconditioned law.
            @test pdf(observe(base, ChainDetection(1.0)), 3) ≈ pdf(base, 3)

            # A detection rule of the caller's own choosing.
            d_custom = observe(base, ChainDetection(n -> min(1.0, 0.1 * n)))
            @test sum(pdf(d_custom, n) for n in 1:10_000) ≈ 1.0 atol = 1.0e-6

            data = ChainSizes([1, 1, 2, 5])
            @test loglikelihood(data, d) ≈ sum(logpdf(d, n) for n in data.data)

            @test_throws ArgumentError ChainDetection(0.0)
            @test_throws ArgumentError ChainDetection(1.5)

            # Two or more consecutive zeros at the start of `base`'s support
            # must not feed the streaming log-sum-exp a -Inf − -Inf term,
            # which gives a NaN normalising constant.
            d_threshold = observe(base, ChainDetection(n -> n < 3 ? 0.0 : 1.0))
            @test isfinite(d_threshold.log_prob_recorded)
            @test pdf(d_threshold, 1) == 0.0
            @test pdf(d_threshold, 2) == 0.0
            unnormalised_threshold = n -> n < 3 ? 0.0 : pdf(base, n)
            manual_threshold = unnormalised_threshold(3) / sum(unnormalised_threshold, 1:10_000)
            @test pdf(d_threshold, 3) ≈ manual_threshold atol = 1.0e-8
        end

        @testset "rand agrees with pdf" begin
            function agrees(d; sizes = 1:8, n = 200_000, seed = 11)
                rng = StableRNG(seed)
                draws = [rand(rng, d) for _ in 1:n]
                return all(sizes) do x
                    p = pdf(d, x)
                    abs(count(==(x), draws) / n - p) <= 5 * sqrt(p * (1 - p) / n) + 1.0e-12
                end
            end
            base = chain_size_distribution(NegBin(0.8, 0.5))
            truncated_law = observe(base, MinimumSize(2))
            @test minimum(rand(StableRNG(1), truncated_law, 1000)) >= 2
            @test agrees(truncated_law; sizes = 2:9)
            @test agrees(observe(base, ChainDetection(0.3)))
            @test agrees(observe(base, ChainDetection(n -> n < 3 ? 0.0 : 0.5)); sizes = 1:9)
            @test agrees(chain_size_distribution(ClusterMixed(R -> NegBin(R, 0.5), Uniform(0.2, 0.9))))
        end
    end

    @testset "IndexChainSize" begin
        @testset "PMF matches the mixture formula" begin
            index = Poisson(0.4)
            off = NegBin(0.6, 0.5)
            d = IndexChainSize(index, off)
            dist = chain_size_distribution(off)

            for n in 1:8
                manual = n == 1 ? pdf(index, 0) : 0.0
                for j in 1:(n - 1)
                    manual += pdf(index, j) *
                        exp(EpiBranch._chain_size_logpdf(dist, n - 1, j))
                end
                @test pdf(d, n) ≈ manual atol = 1.0e-12
            end

            # n = 1 is exactly "the index case has no secondary cases".
            @test pdf(d, 1) ≈ pdf(index, 0)
            @test pdf(d, 0) == 0.0
        end

        @testset "PMF matches the manual formula for a generic offspring" begin
            # For a HittingTimeChainSize dist, the mixture sum must share one
            # hitting-time coefficient table across secondary-case counts, so
            # a chain size of a few hundred stays practical.
            index = Poisson(0.4)
            off = DiscreteNonParametric([0, 1, 2], [0.5, 0.3, 0.2])
            d = IndexChainSize(index, off)
            dist = chain_size_distribution(off)
            @test dist isa EpiBranch.HittingTimeChainSize

            for n in 1:10
                manual = n == 1 ? pdf(index, 0) : 0.0
                for j in 1:(n - 1)
                    manual += pdf(index, j) *
                        exp(EpiBranch._chain_size_logpdf(dist, n - 1, j))
                end
                @test pdf(d, n) ≈ manual atol = 1.0e-12
            end

            @test isfinite(pdf(d, 150))
        end

        @testset "Normalises to 1 for subcritical later-generation offspring" begin
            d = IndexChainSize(Poisson(2.5), NegBin(0.6, 0.5))
            @test sum(pdf(d, n) for n in 1:300) ≈ 1.0 atol = 1.0e-6
        end

        @testset "Mean" begin
            index = Poisson(0.4)
            off = NegBin(0.6, 0.5)
            d = IndexChainSize(index, off)
            @test mean(d) ≈ 1 + mean(index) * mean(chain_size_distribution(off))
        end

        @testset "Same offspring for index and later cases matches the base law" begin
            # The mixture formula with index == offspring is the branching
            # process's own total-progeny recursion, so it must reproduce the
            # base chain-size law exactly.
            off = NegBin(0.6, 0.5)
            d = IndexChainSize(off, off)
            base = chain_size_distribution(off)
            for n in 1:8
                @test pdf(d, n) ≈ pdf(base, n) atol = 1.0e-10
            end
        end

        @testset "Later-case offspring given only as a pmf (the issue's reproduction)" begin
            # Previously a MethodError: a GeneratingFunctionOffspring built
            # from a pmf had no chain_size_distribution to build on.
            later = NegBin(0.6, 0.5)
            off = GeneratingFunctionOffspring([pdf(later, k) for k in 0:200])
            d = IndexChainSize(Poisson(0.4), off)
            base = IndexChainSize(Poisson(0.4), later)
            for n in 1:8
                @test pdf(d, n) ≈ pdf(base, n) atol = 1.0e-8
            end
        end

        @testset "rand matches the analytical mean" begin
            d = IndexChainSize(Poisson(0.4), NegBin(0.6, 0.5))
            rng = StableRNG(1)
            draws = [rand(rng, d) for _ in 1:20_000]
            @test mean(draws) ≈ mean(d) atol = 0.05
        end

        @testset "Bounds" begin
            d = IndexChainSize(Poisson(0.4), Poisson(0.5))
            @test minimum(d) == 1
            @test maximum(d) == Inf
            @test insupport(d, 1)
            @test !insupport(d, 0)
        end

        @testset "loglikelihood on ChainSizes" begin
            index = Poisson(0.4)
            off = NegBin(0.6, 0.5)
            d = IndexChainSize(index, off)
            data = ChainSizes([1, 2, 5, 1, 3])

            ll = loglikelihood(data, d)
            @test ll ≈ sum(logpdf(d, n) for n in data.data)

            # A separate index-case offspring gives a different likelihood
            # than assuming one shared offspring law throughout.
            @test ll != loglikelihood(data, off)

            # Multi-seed clusters are not defined for a mixed index offspring.
            @test_throws ArgumentError loglikelihood(ChainSizes([5]; seeds = [2]), d)
        end
    end

    @testset "ThinnedChainSize" begin
        @testset "rand matches the pdf" begin
            d = ThinnedChainSize(chain_size_distribution(NegBin(0.6, 0.5)), 0.7)
            rng = StableRNG(1)
            draws = [rand(rng, d) for _ in 1:20_000]
            @test all(>=(1), draws)
            @test mean(==(1), draws) ≈ pdf(d, 1) atol = 0.01
            @test mean(==(2), draws) ≈ pdf(d, 2) atol = 0.01
        end

        @testset "rejects a non-positive detection_prob" begin
            base = chain_size_distribution(Poisson(0.5))
            @test_throws ArgumentError ThinnedChainSize(base, 0.0)
            @test_throws ArgumentError ThinnedChainSize(base, -0.1)
            @test_throws ArgumentError ThinnedChainSize(base, 1.1)
        end
    end

    @testset "Chain size likelihood" begin
        @testset "Basic evaluation" begin
            ll = loglikelihood(ChainSizes([1, 1, 2, 1, 3]), Poisson(0.5))
            @test isfinite(ll)
            @test ll < 0.0
        end

        @testset "Higher λ gives different likelihood" begin
            data = ChainSizes([1, 1, 1, 2, 1])
            ll1 = loglikelihood(data, Poisson(0.3))
            ll2 = loglikelihood(data, Poisson(0.8))
            @test ll1 != ll2
        end

        @testset "NegBin offspring" begin
            ll = loglikelihood(ChainSizes([1, 2, 1, 3, 1]), NegBin(0.8, 0.5))
            @test isfinite(ll)
        end

        @testset "Poisson and NegBin match the chain-size law" begin
            data = ChainSizes([1, 1, 2, 1, 3, 5])
            @test loglikelihood(data, Poisson(0.6)) ≈
                sum(n -> logpdf(EpiBranch.Borel(0.6), n), data.data)
            @test loglikelihood(data, NegBin(0.6, 0.5)) ≈
                sum(n -> logpdf(GammaBorel(0.5, 0.6), n), data.data)
        end

        @testset "Zero-mean Poisson gives 0 or -Inf, not NaN" begin
            @test loglikelihood(ChainSizes([1, 2]), Poisson(0.0)) == -Inf
        end

        @testset "Large dispersion tracks the Poisson limit" begin
            # With `k` far above `R`, the log-likelihood must survive the
            # cancellation between the gamma ratio and the power terms.
            for k in (1.0e10, 1.0e12, 1.0e14, 1.0e16, 1.0e20)
                for x in (1, 2, 3, 7)
                    @test EpiBranch._gammaborel_logpdf(k, 0.5, x) ≈
                        logpdf(EpiBranch.Borel(0.5), x) rtol = 1.0e-6
                    @test EpiBranch._gammaborel_logpdf(k, 0.5, x, 1) <= 0
                end
                # Two seeds: s / x * exp(-R x) (R x)^(x - s) / (x - s)!
                @test EpiBranch._gammaborel_logpdf(k, 0.5, 4, 2) ≈
                    log(2 / 4) - 0.5 * 4 + 2 * log(0.5 * 4) - log(2) rtol = 1.0e-6
                @test EpiBranch._poisson_gamma_logpdf(k, 0.5, 3) ≈
                    logpdf(EpiBranch.Borel(0.5), 3) rtol = 1.0e-6
            end
            @test extinction_probability(2.0, 1.0e16) ≈ extinction_probability(Poisson(2.0)) rtol = 1.0e-6
            @test extinction_probability(2.0, 1.0e14) ≈ extinction_probability(Poisson(2.0)) rtol = 1.0e-6
        end

        @testset "Extreme dispersion stays finite" begin
            # k ≳ 1e16·R swamps R in the floating-point sum
            # k + R inside NegBin's p = k / (k + R), so R rounds to exactly 0
            # and GammaBorel(k, 0) — the degenerate "no onward transmission"
            # law — is the best the stored NegativeBinomial can give. The
            # likelihood must land there rather than throwing, returning NaN,
            # or silently falling back to simulation.
            data = ChainSizes([1, 2, 3])
            huge_k = NegBin(0.5, 1.0e16)
            @test loglikelihood(data, huge_k) == -Inf
            @test loglikelihood(ChainSizes([1]), huge_k) == 0.0
            d_huge = chain_size_distribution(huge_k)
            @test d_huge isa GammaBorel && d_huge.k == 1.0e16 && d_huge.R == 0.0
            @test loglikelihood(data, BranchingProcess(huge_k)) == -Inf

            # k ≲ 1e-16·R must not hit a spurious Gamma-function pole from
            # catastrophic cancellation in k * x + x - s at x == s, which
            # would give +Inf instead of a finite log-likelihood.
            tiny_k = NegBin(0.5, 1.0e-17)
            @test isfinite(loglikelihood(data, tiny_k))

            # Well before that floating-point boundary, large k must still
            # approach the Poisson/Borel limit rather than jump straight from
            # "matches Poisson" to "degenerate".
            data2 = ChainSizes([1, 2, 3, 1, 4])
            @test loglikelihood(data2, NegBin(0.5, 1.0e8)) ≈
                loglikelihood(data2, Poisson(0.5)) atol = 1.0e-4
        end

        @testset "Supercritical Poisson uses the actual mean (no clamp)" begin
            # The Poisson mean must not be clamped to the critical value 1:
            # evaluate the defective Borel PMF at the true μ, so the likelihood
            # keeps varying for R > 1 rather than flattening.
            ll = loglikelihood(ChainSizes([3]), Poisson(1.5))
            @test ll ≈ EpiBranch._borel_logpdf(1.5, 3) atol = 1.0e-10
            @test !isapprox(ll, EpiBranch._borel_logpdf(1.0, 3); atol = 1.0e-3)
            # Distinct means above 1 give distinct likelihoods (not a plateau).
            data = ChainSizes([2, 3, 4])
            @test loglikelihood(data, Poisson(1.5)) != loglikelihood(data, Poisson(2.5))
        end

        @testset "With partial observation" begin
            mk(p) = ModelSpec(
                BranchingProcess(Poisson(0.5));
                progression = _rep(p)
            )

            ll = loglikelihood(ChainSizes([1, 1, 2]), mk(0.8))
            @test isfinite(ll)

            # ρ = 1 should agree with the bare offspring likelihood.
            ll_full = loglikelihood(ChainSizes([1, 1, 2]), mk(1.0))
            ll_bare = loglikelihood(ChainSizes([1, 1, 2]), Poisson(0.5))
            @test ll_full ≈ ll_bare atol = 1.0e-6

            # Stricter detection should lower the likelihood for small sizes.
            ll_strict = loglikelihood(ChainSizes([1, 1, 2]), mk(0.3))
            @test isfinite(ll_strict)

            # Reporting delay is irrelevant for closed-outbreak chain
            # sizes — same answer regardless of delay distribution.
            ll_with_delay = loglikelihood(
                ChainSizes([1, 1, 2]),
                ModelSpec(
                    BranchingProcess(Poisson(0.5));
                    progression = _rep(0.7, LogNormal(1.0, 0.5))
                )
            )
            ll_no_delay = loglikelihood(
                ChainSizes([1, 1, 2]),
                ModelSpec(
                    BranchingProcess(Poisson(0.5));
                    progression = _rep(0.7)
                )
            )
            @test ll_with_delay ≈ ll_no_delay atol = 1.0e-12
        end

        @testset "ThinnedChainSize conditions on at least one detection" begin
            # A chain with no detected case leaves no trace in the data, so
            # the law of observed sizes (n >= 1) must sum to 1, not to
            # P(at least one detection).
            d = ThinnedChainSize(chain_size_distribution(Poisson(0.5)), 0.5)
            @test sum(pdf(d, n) for n in 1:500) ≈ 1.0 atol = 1.0e-6

            # Conditioned pdf(d, 1) matches size-1's share of simulated
            # chains with at least one reported case.
            model = ModelSpec(
                BranchingProcess(Poisson(0.5));
                progression = _rep(0.5)
            )
            rng = StableRNG(1)
            sizes = Int[]
            for _ in 1:50_000
                state = simulate(model; rng)
                n = count(
                    ind -> EpiBranch.is_infected(ind) &&
                        ind.state[:reported],
                    individuals(state)
                )
                n > 0 && push!(sizes, n)
            end
            @test pdf(d, 1) ≈ mean(==(1), sizes) atol = 0.01

            # The documented ten-chain Poisson(0.9) example: conditioning
            # raises the log-likelihood at detection 0.7 above full detection.
            data = ChainSizes([1, 1, 2, 1, 3, 1, 1, 5, 1, 2])
            mk09(p) = ModelSpec(
                BranchingProcess(Poisson(0.9));
                progression = _rep(p)
            )
            ll_full = loglikelihood(data, mk09(1.0))
            ll_07 = loglikelihood(data, mk09(0.7))
            @test ll_full ≈ -14.987159110200091 atol = 1.0e-6
            @test ll_07 ≈ -14.67 atol = 0.01
            @test ll_07 > ll_full
        end

        @testset "Cluster-level heterogeneity" begin
            data = ChainSizes([1, 1, 2, 3, 1])

            # Narrow mixing should approximately match a fixed offspring
            o_narrow = ClusterMixed(
                R -> NegBin(R, 0.5),
                truncated(Normal(0.8, 0.001); lower = 0.0, upper = 0.999)
            )
            ll_narrow = loglikelihood(data, o_narrow)
            ll_fixed = loglikelihood(data, NegBin(0.8, 0.5))
            @test ll_narrow ≈ ll_fixed atol = 0.05

            # Wider mixing gives a finite but different likelihood
            o_wide = ClusterMixed(R -> NegBin(R, 0.5), Gamma(2.0, 0.3))
            ll_wide = loglikelihood(data, o_wide)
            @test isfinite(ll_wide)
            @test ll_wide != ll_fixed

            # Poisson + Gamma: dispatch picks closed-form PoissonGammaChainSize
            k, R = 0.5, 0.8
            cm = ClusterMixed(Poisson, Gamma(k, R / k))
            @test chain_size_distribution(cm) isa PoissonGammaChainSize
            data_pg = ChainSizes([1, 1, 2, 3, 1, 4])
            ll_cm = loglikelihood(data_pg, cm)
            d_closed = PoissonGammaChainSize(k, R)
            ll_closed = sum(logpdf(d_closed, n) for n in data_pg.data)
            @test ll_cm ≈ ll_closed atol = 1.0e-8

            # Quadrature fallback for non-closed-form combinations agrees with
            # the closed form when the combination reduces to Poisson + Gamma
            cm_quad = ClusterMixed(λ -> Poisson(λ), Gamma(k, R / k))
            ll_quad = loglikelihood(data_pg, cm_quad)
            @test ll_quad ≈ ll_closed atol = 0.05
        end

        @testset "Cluster-mixed chain size averages over the whole mixing law" begin
            # Discrete mixing: exact weighted sum of Borel-type probabilities.
            o = ClusterMixed(Poisson, DiscreteNonParametric([0.3, 0.6], [0.5, 0.5]))
            @test pdf(chain_size_distribution(o), 1) ≈
                0.5 * exp(-0.3) + 0.5 * exp(-0.6)
            @test isfinite(loglikelihood(ChainSizes([1, 2, 1]), o))

            # Continuous mixing: no mass dropped from the tails.
            build = R -> NegBin(R, 0.5)
            g = ClusterMixed(build, Gamma(2.0, 0.3))
            expected = EpiBranch._mixture_expectation(
                θ -> pdf(chain_size_distribution(build(θ)), 1), Gamma(2.0, 0.3)
            )
            @test pdf(chain_size_distribution(g), 1) ≈ expected rtol = 1.0e-8
        end

        @testset "Cluster-mixed reproduction number and extinction probability" begin
            # A two-point mixing law gives the average of the single-type results.
            two_point = ClusterMixed(Poisson, DiscreteNonParametric([0.5, 2.0], [0.5, 0.5]))
            @test reproduction_number(two_point) ≈ 1.25
            @test extinction_probability(two_point) ≈
                0.5 + 0.5 * extinction_probability(Poisson(2.0)) atol = 1.0e-8
            @test epidemic_probability(two_point) ≈ 1 - extinction_probability(two_point)

            # Quadrature over a continuous mixing law matches the closed-form mean,
            # and a function builder agrees with the Poisson marker.
            k, R = 2.0, 1.2
            cm = ClusterMixed(Poisson, Gamma(k, R / k))
            cm_fn = ClusterMixed(λ -> Poisson(λ), Gamma(k, R / k))
            @test reproduction_number(cm) ≈ R
            @test reproduction_number(cm_fn) ≈ R atol = 1.0e-6
            @test extinction_probability(cm_fn) ≈ extinction_probability(cm)

            # A mixing law concentrated at one value reduces to the fixed law.
            narrow = ClusterMixed(
                R -> NegBin(R, 0.5),
                truncated(Normal(2.0, 1.0e-6); lower = 1.9, upper = 2.1)
            )
            @test reproduction_number(narrow) ≈ 2.0 atol = 1.0e-6
            @test extinction_probability(narrow) ≈ extinction_probability(2.0, 0.5) atol = 1.0e-6

            # A degenerate law has its own PGF derivative; a geometric law sums the
            # truncated series and matches NegBin with k = 1, whose extinction
            # probability is 1/R.
            @test EpiBranch._pgf_derivative(Dirac(0), 0.3) == 0.0
            @test EpiBranch._pgf_derivative(Dirac(3), 0.5) ≈ 0.75
            @test EpiBranch._pgf_derivative(Geometric(1 / 3), 0.5) ≈
                EpiBranch._pgf_derivative(NegBin(2.0, 1.0), 0.5)
            degenerate = ClusterMixed(
                θ -> Dirac(round(Int, θ)),
                DiscreteNonParametric([0.0, 2.0], [0.3, 0.7])
            )
            @test extinction_probability(degenerate) ≈ 0.3
            geometric = ClusterMixed(
                θ -> Geometric(1 / (1 + θ)),
                DiscreteNonParametric([0.5, 2.0], [0.4, 0.6])
            )
            @test extinction_probability(geometric) ≈ 0.4 + 0.6 * 0.5 atol = 1.0e-8

            # Newton's method stopped early warns and returns an iterate below
            # the root, since the iterates rise towards it.
            stop_early = () -> EpiBranch._extinction_at_fixed_law(
                Poisson(2.0);
                tol = 1.0e-12, max_iter = 2
            )
            early = @test_logs (:warn, r"without converging") match_mode = :any stop_early()
            @test 0 < early < extinction_probability(Poisson(2.0))

            # Near-critical laws converge without warning and match a precise root.
            @test (
                @test_logs EpiBranch._extinction_at_fixed_law(
                    Poisson(1.0001);
                    tol = 1.0e-12, max_iter = 1000
                )
            ) ≈ 0.9998000266635559 atol = 1.0e-10

            # The model and ModelSpec forms delegate to the offspring.
            nb = ClusterMixed(R -> NegBin(R, 0.5), Gamma(4.0, 0.5))
            model = BranchingProcess(nb, Exponential(5.0))
            @test reproduction_number(model) ≈ reproduction_number(nb)
            @test extinction_probability(ModelSpec(model)) ≈ extinction_probability(nb)

            # The average reproduction number is no threshold: a mixture with
            # mean below 1 still has chains that take off.
            @test reproduction_number(ClusterMixed(Poisson, Gamma(0.5, 1.6))) < 1
            @test epidemic_probability(ClusterMixed(Poisson, Gamma(0.5, 1.6))) > 0

            # For a mixture straddling R = 1, integrating the single-type result
            # over θ directly, split at the threshold, gives the same value.
            straddling = Gamma(0.5, 1.6)
            direct = cdf(straddling, 1.0) +
                EpiBranch.quadgk(
                θ -> extinction_probability(
                    Poisson(θ); tol = 1.0e-14,
                    max_iter = 10^7
                ) * pdf(straddling, θ),
                1.0, 1.001, 1.01, 1.1, 2.0, Inf; rtol = 1.0e-10
            )[1]
            @test extinction_probability(ClusterMixed(Poisson, straddling)) ≈ direct atol = 1.0e-7

            # Simulation agrees: each run draws θ for its index case. Chains are
            # capped at `max_cases`, which counts large chains that would still
            # die out as outbreaks, so the mixture here sits mostly above R = 1.
            bp = BranchingProcess(nb, Exponential(1.0))
            rng = StableRNG(11)
            extinct = mean(simulate(bp; max_cases = 500, rng).extinct for _ in 1:4000)
            @test extinct ≈ extinction_probability(nb) atol = 0.03
        end

        @testset "Multi-seed and right-censored chain sizes" begin
            @testset "Independent mixed rates per seed" begin
                cm = ClusterMixed(Poisson, Gamma(2.0, 0.3))
                for offspring in (cm, ClusterMixed(Poisson, Uniform(0.1, 0.7)))
                    law = chain_size_distribution(offspring)
                    for x in 2:8
                        expected = sum(pdf(law, j) * pdf(law, x - j) for j in 1:(x - 1))
                        @test exp(loglikelihood(ChainSizes([x]; seeds = [2]), offspring)) ≈ expected
                    end
                    for x in 3:8
                        expected = sum(
                            pdf(law, i) * pdf(law, j) * pdf(law, x - i - j)
                                for i in 1:(x - 2) for j in 1:(x - i - 1)
                        )
                        @test exp(EpiBranch._chain_size_logpdf(law, x, 3)) ≈ expected
                    end
                    @test EpiBranch._chain_size_logpdf(law, 1, 2) == -Inf
                    @test EpiBranch._chain_size_logpdf(law, 2, 0) == -Inf
                    @test EpiBranch._chain_size_logpdf(law, 4, 1) == logpdf(law, 4)
                    @test exp(EpiBranch._chain_size_right_tail_logprob(law, 4, 2)) ≈
                        1 - pdf(law, 1)^2 - 2 * pdf(law, 1) * pdf(law, 2)
                    index_law = IndexChainSize(DiscreteNonParametric([2], [1.0]), offspring)
                    @test pdf(index_law, 4) ≈ 2 * pdf(law, 1) * pdf(law, 2)
                end
                @test exp(loglikelihood(ChainSizes([2]; seeds = [2]), cm)) ≈ (1.3)^(-4)

                law = PoissonGammaChainSize(2.0, 0.6)
                @test EpiBranch._chain_size_logpdf(law, 2001, 2000) ≈
                    log(2000) + 1999 * logpdf(law, 1) + logpdf(law, 2)
                f = θ -> EpiBranch._chain_size_logpdf(PoissonGammaChainSize(θ[1], θ[2]), 5, 3)
                reference = θ -> begin
                    d = PoissonGammaChainSize(θ[1], θ[2])
                    log(3 * pdf(d, 1)^2 * pdf(d, 3) + 3 * pdf(d, 1) * pdf(d, 2)^2)
                end
                @test ForwardDiff.gradient(f, [2.0, 0.6]) ≈
                    ForwardDiff.gradient(reference, [2.0, 0.6])

                model = BranchingProcess(cm)
                dist = chain_size_distribution(model; seeds = [2], n_initial = 2, max_cases = 30)
                rng = StableRNG(669)
                draws = rand(rng, dist, 4000)
                @test mean(draws .== 2) ≈ exp(logpdf(dist, [2])) atol = 0.025
            end

            # Default-metadata path matches the direct distribution PMF.
            d = GammaBorel(0.5, 0.8)
            data = ChainSizes([1, 1, 2, 3, 1])
            @test loglikelihood(data, NegBin(0.8, 0.5)) ≈
                sum(logpdf(d, n) for n in data.data)

            # Multi-seed s=2 agrees with the single-seed self-convolution
            # (the PMF from two independent index cases is the convolution
            # of two single-seed PMFs).
            function brute_s2(d, x)
                s = 0.0
                for m in 1:(x - 1)
                    s += pdf(d, m) * pdf(d, x - m)
                end
                return s
            end
            for x in 2:8
                formula = exp(EpiBranch._chain_size_logpdf(d, x, 2))
                @test formula ≈ brute_s2(d, x) atol = 1.0e-10
            end

            # Poisson (Borel) and PoissonGammaChainSize also support the
            # multi-seed formula via _chain_size_logpdf.
            @test isfinite(loglikelihood(ChainSizes([3, 5]; seeds = [2, 2]), Poisson(0.6)))
            @test isfinite(
                loglikelihood(
                    ChainSizes([3, 5]; seeds = [2, 2]),
                    ClusterMixed(Poisson, Gamma(0.5, 0.8 / 0.5))
                )
            )

            # Constructor validation: seeds must be ≥ 1 and ≤ observed size.
            @test_throws ArgumentError ChainSizes([3]; seeds = [0])
            @test_throws ArgumentError ChainSizes([2]; seeds = [3])
            @test_throws ArgumentError ChainSizes([3]; seeds = [1, 1])
        end

        @testset "Right tail does not underflow" begin
            logsumexp_tail(d, x, s) =
                log(sum(exp(EpiBranch._chain_size_logpdf(d, n, s)) for n in x:5000))
            d = chain_size_distribution(Poisson(0.3))
            @test isfinite(logccdf(d, 99))
            @test logccdf(d, 99) ≈ logsumexp_tail(d, 100, 1)
            @test logccdf(d, 99) >= logpdf(d, 100)
            @test isfinite(loglikelihood(ChainSizes([100]), Poisson(0.3); prob_concluded = [0.0]))
            classes = ChainSizeClasses([1, 100], [99, Inf], [10, 1])
            @test isfinite(loglikelihood(classes, Poisson(0.3)))
            # Multiple seeds.
            b = Borel(0.6)
            @test EpiBranch._chain_size_right_tail_logprob(b, 150, 3) ≈
                logsumexp_tail(b, 150, 3) rtol = 1.0e-6
            # GammaBorel stays finite and ordered.
            g = GammaBorel(2.0, 0.3)
            @test isfinite(logccdf(g, 80))
            @test logccdf(g, 80) <= logccdf(g, 40)
            # Supercritical: the infinite-chain mass is included.
            sup = Borel(1.5)
            q = extinction_probability(Poisson(1.5))
            tail = exp(EpiBranch._chain_size_right_tail_logprob(sup, 200, 1))
            @test tail ≈ 1 - q rtol = 1.0e-6
            # Near-critical laws use the complement, which avoids truncating the heavy tail.
            for b in (Borel(0.99), Borel(1.0)), x in (50, 100, 200)
                @test EpiBranch._chain_size_right_tail_logprob(b, x, 1) ≈
                    log(1 - sum(exp(EpiBranch._chain_size_logpdf(b, j, 1)) for j in 1:(x - 1))) rtol = 1.0e-8
            end
            # Beyond the default summation cap the tail is not truncated.
            near = Borel(0.99)
            lt = EpiBranch._chain_size_right_tail_logprob(near, 250_000, 1)
            @test isfinite(lt)
            @test lt < log(1.0e-4)
            @test lt > EpiBranch._chain_size_right_tail_logprob(near, 400_000, 1)
            # Agrees with the complement where that is accurate.
            @test EpiBranch._chain_size_right_tail_logprob(Borel(0.8), 10, 2) ≈
                log(1 - sum(exp(EpiBranch._chain_size_logpdf(Borel(0.8), j, 2)) for j in 2:9))
        end

        @testset "Real-time mixture likelihood and end_of_outbreak_probability" begin
            # Right-tail helper: P(X ≥ s) = 1 ⇒ logright_tail = 0.
            d = GammaBorel(0.5, 0.8)
            @test EpiBranch._chain_size_right_tail_logprob(d, 1, 1) == 0.0
            @test EpiBranch._chain_size_right_tail_logprob(d, 2, 2) == 0.0

            # log P(X = x) + log P(X ≥ x + 1) sums consistently with the
            # PMF: P(X = x) + P(X ≥ x + 1) = P(X ≥ x).
            for x in 2:8
                pmf = exp(EpiBranch._chain_size_logpdf(d, x, 1))
                tail_below = exp(EpiBranch._chain_size_right_tail_logprob(d, x, 1))
                tail_above = exp(EpiBranch._chain_size_right_tail_logprob(d, x + 1, 1))
                @test tail_below ≈ pmf + tail_above atol = 1.0e-9
            end

            # prob_concluded == ones reproduces the concluded-only likelihood.
            data = ChainSizes([1, 1, 2, 3])
            @test loglikelihood(data, NegBin(0.8, 0.5)) ≈
                loglikelihood(data, NegBin(0.8, 0.5); prob_concluded = [1.0, 1.0, 1.0, 1.0])

            # prob_concluded == zeros ⇒ all clusters ongoing (right-tail only).
            ll_ongoing = loglikelihood(
                data, NegBin(0.8, 0.5);
                prob_concluded = [0.0, 0.0, 0.0, 0.0]
            )
            d = GammaBorel(0.5, 0.8)
            ll_expected = sum(
                EpiBranch._chain_size_right_tail_logprob(d, x, 1)
                    for x in data.data
            )
            @test ll_ongoing ≈ ll_expected

            # Mixture: ll bounded between the all-concluded and all-ongoing ends.
            ll_mid = loglikelihood(
                data, NegBin(0.8, 0.5);
                prob_concluded = [0.5, 0.5, 0.5, 0.5]
            )
            ll_concluded = loglikelihood(data, NegBin(0.8, 0.5))
            @test min(ll_concluded, ll_ongoing) <= ll_mid <= max(ll_concluded, ll_ongoing)

            # Likelihood-time validation of `prob_concluded`.
            @test_throws ArgumentError loglikelihood(
                data, NegBin(0.8, 0.5); prob_concluded = [0.5, 0.5]
            )     # wrong length
            @test_throws ArgumentError loglikelihood(
                data, NegBin(0.8, 0.5); prob_concluded = [0.5, 0.5, 0.5, 1.1]
            )  # out of [0, 1]
            @test_throws ArgumentError loglikelihood(
                data, NegBin(0.8, 0.5); prob_concluded = [-0.1, 0.5, 0.5, 0.5]
            )

            # end_of_outbreak_probability: G(0) at τ=0, → 1 as τ → ∞, monotone.
            GT = Gamma(2.78, 1.8)
            R, k = 2.5, 0.1
            @test end_of_outbreak_probability(R, k, GT, 0.0) ≈ (k / (k + R))^k
            @test end_of_outbreak_probability(R, k, GT, Inf) == 1.0
            taus = 0.0:1.0:30.0
            πs = [end_of_outbreak_probability(R, k, GT, τ) for τ in taus]
            @test issorted(πs)
            @test all(0 .<= πs .<= 1)

            # Poisson overload: π(τ=0) = exp(-R); → 1 as τ → ∞.
            @test end_of_outbreak_probability(Poisson(R), GT, 0.0) ≈ exp(-R)
            @test end_of_outbreak_probability(Poisson(R), GT, Inf) == 1.0

            # k = Inf is the Poisson limit, including for large finite k and for clusters.
            for τ in (0.0, 5.0, 20.0, Inf)
                @test end_of_outbreak_probability(R, Inf, GT, τ) ==
                    end_of_outbreak_probability(Poisson(R), GT, τ)
                @test end_of_outbreak_probability(R, 1.0e8, GT, τ) ≈
                    end_of_outbreak_probability(Poisson(R), GT, τ) rtol = 1.0e-5
            end
            @test end_of_outbreak_probability(2.0, Inf, Gamma(2.5, 2.0), 5.0) ≈ 0.4353 atol = 1.0e-4
            @test end_of_outbreak_probability(R, Inf, GT, [1.0, 4.0], [2, 0]) ≈
                end_of_outbreak_probability(Poisson(R), GT, 1.0) *
                end_of_outbreak_probability(Poisson(R), GT, 4.0)
            @test end_of_outbreak_probability(0.0, 0.5, GT, 5.0) == 1.0

            # Invalid R or k is an error.
            @test_throws ArgumentError end_of_outbreak_probability(R, -1.0, GT, 5.0)
            @test_throws ArgumentError end_of_outbreak_probability(R, 0.0, GT, 5.0)
            @test_throws ArgumentError end_of_outbreak_probability(-1.0, k, GT, 5.0)
            @test_throws ArgumentError end_of_outbreak_probability(R, NaN, GT, 5.0)

            # NegBin offspring overload agrees with the (R, k) form.
            @test end_of_outbreak_probability(NegBin(R, k), GT, 5.0) ≈
                end_of_outbreak_probability(R, k, GT, 5.0)

            # BranchingProcess overload agrees with the offspring/gt one.
            bp = BranchingProcess(NegBin(R, k), GT)
            @test end_of_outbreak_probability(bp, 5.0) ≈
                end_of_outbreak_probability(R, k, GT, 5.0)

            # A calendar scaling the window's kernel is read as the bare
            # kernel here, with no way to apply the schedule, so this must
            # be refused instead.
            scheduled = BranchingProcess(
                Infectiousness(
                    NegBin(R, k); kernel = GT, calendar = Steps([5.0], [1.0, 0.1])
                )
            )
            @test_throws ArgumentError end_of_outbreak_probability(scheduled, 5.0)

            # A `Reporting` step below certainty is under-reporting, which
            # needs the Volterra recursion that is not implemented, so it is
            # refused.
            rm = ModelSpec(
                BranchingProcess(NegBin(R, k), GT);
                progression = [Reporting(delay = Dirac(0.0), probability = 0.5, from = :infection)]
            )
            @test_throws ArgumentError end_of_outbreak_probability(rm, 5.0)
            # A `Reporting` step at probability 1 from infection is full reporting.
            full = ModelSpec(
                BranchingProcess(NegBin(R, k), GT);
                progression = [Reporting(delay = Dirac(0.0), probability = 1.0, from = :infection)]
            )
            @test end_of_outbreak_probability(full, 5.0) ≈
                end_of_outbreak_probability(R, k, GT, 5.0)
            # From onset, asymptomatic cases are never reported. Probability 1 is
            # then not full reporting, unless there are no asymptomatic cases.
            onset_rep = [Reporting(delay = Dirac(0.0), probability = 1.0)]
            asym = ModelSpec(
                BranchingProcess(NegBin(R, k), GT);
                progression = onset_rep,
                attributes = clinical_presentation(
                    incubation_period = LogNormal(1.5, 0.5), prob_asymptomatic = 0.5
                )
            )
            @test_throws ArgumentError end_of_outbreak_probability(asym, 5.0)
            sympt = ModelSpec(
                BranchingProcess(NegBin(R, k), GT);
                progression = onset_rep,
                attributes = clinical_presentation(
                    incubation_period = LogNormal(1.5, 0.5), prob_asymptomatic = 0.0
                )
            )
            @test end_of_outbreak_probability(sympt, 5.0) ≈
                end_of_outbreak_probability(R, k, GT, 5.0)

            # Vector-of-τ overload returns same elements.
            πs_vec = end_of_outbreak_probability(R, k, GT, collect(taus))
            @test πs_vec ≈ πs

            # Whole-cluster probability (reproducing the issue): the single
            # most-recent-case value overstates the probability that a
            # multi-case cluster is over; the correct value is the product
            # of every case's own per-case value.
            off = NegBin(0.95, 0.18)
            gt = Gamma(2.7, 5.7)
            onsets = [0.0, 3.0, 5.0, 6.0]
            t = 10.0
            τs_cluster = t .- onsets
            π_single = end_of_outbreak_probability(off, gt, t - maximum(onsets))
            π_cluster = end_of_outbreak_probability(off, gt, τs_cluster, zeros(Int, 4))
            @test π_single ≈ 0.7526241613762737 atol = 1.0e-10
            @test π_cluster ≈ 0.4035540261764777 atol = 1.0e-10
            @test π_cluster < π_single

            # Known secondary case counts weight each case's own value by
            # (k + a) / k: a case already known to have transmitted counts
            # for less towards the cluster being over.
            secondary_cases = [2, 1, 0, 0]
            π_known = end_of_outbreak_probability(off, gt, τs_cluster, secondary_cases)
            @test π_known ≈ 0.023324192270623437 atol = 1.0e-10
            @test π_known < π_cluster

            # All-zero secondary_cases matches the plain product of the
            # per-case values.
            @test π_cluster ≈ prod(end_of_outbreak_probability(off, gt, τ) for τ in τs_cluster)

            # The (R, k) and offspring-dispatched forms agree.
            @test end_of_outbreak_probability(mean(off), off.r, gt, τs_cluster, secondary_cases) ≈
                π_known

            # Validation: mismatched lengths and negative counts are rejected.
            @test_throws ArgumentError end_of_outbreak_probability(off, gt, τs_cluster, [0, 0])
            @test_throws ArgumentError end_of_outbreak_probability(
                off, gt, τs_cluster, [-1, 0, 0, 0]
            )

            # End-to-end: end_of_outbreak_probability feeds the prob_concluded kwarg
            # and the mixture likelihood evaluates without error.
            sizes = [1, 2, 100, 1766]
            seeds = [1, 1, 3, 17]
            taus_data = [0.0, 7.0, 0.0, 0.0]
            π_vals = [end_of_outbreak_probability(R, k, GT, τ) for τ in taus_data]
            data_endo = ChainSizes(sizes; seeds = seeds)
            ll = loglikelihood(data_endo, NegBin(R, k); prob_concluded = π_vals)
            @test isfinite(ll)
        end

        @testset "MinimumSize conditions the chain-size law" begin
            off = NegBin(0.8, 0.5)
            dist = chain_size_distribution(off)
            data = ChainSizes([2, 3, 5])
            truncated = observe(dist, MinimumSize(2))

            # Conditioning formula: L_i = log P(X = x_i) - log P(X >= min_size).
            ll = loglikelihood(data, truncated)
            manual = sum(
                EpiBranch._chain_size_logpdf(dist, x, 1) -
                    EpiBranch._chain_size_right_tail_logprob(dist, 2, 1)
                    for x in data.data
            )
            @test ll ≈ manual atol = 1.0e-10

            # `MinimumSize(1)` records everything, so it is the unconditioned law.
            @test loglikelihood(data, observe(dist, MinimumSize(1))) ≈
                loglikelihood(data, off)

            # Conditioning raises the log-likelihood relative to the
            # unconditioned one, dividing by P(X >= min_size) < 1.
            unconditioned = sum(EpiBranch._chain_size_logpdf(dist, x, 1) for x in data.data)
            @test ll > unconditioned

            # A cluster below the recorded minimum has no density under the law.
            @test logpdf(truncated, 1) == -Inf
            @test loglikelihood(ChainSizes([1, 3]), truncated) == -Inf
            @test minimum(truncated) == 2
            @test !insupport(truncated, 1)
            @test insupport(truncated, 2)

            # The conditioning follows each cluster's own seed count.
            multi = ChainSizes([4, 5]; seeds = [1, 2])
            @test loglikelihood(multi, observe(chain_size_distribution(Poisson(0.5)), MinimumSize(3))) ≈
                sum(
                EpiBranch._chain_size_logpdf(Borel(0.5), multi.data[i], multi.seeds[i]) -
                    EpiBranch._chain_size_right_tail_logprob(Borel(0.5), 3, multi.seeds[i])
                    for i in eachindex(multi.data)
            ) atol = 1.0e-10

            # Composes with prob_concluded.
            ll_pc = loglikelihood(
                ChainSizes([2, 3]), observe(dist, MinimumSize(2));
                prob_concluded = [0.5, 0.5]
            )
            @test isfinite(ll_pc)

            @test_throws ArgumentError MinimumSize(0)
        end

        @testset "ChainDetection records whole chains by size" begin
            off = NegBin(0.8, 0.5)
            dist = chain_size_distribution(off)
            q = 0.4
            data = ChainSizes([1, 2, 3, 5])
            d = observe(dist, ChainDetection(q))

            ll = loglikelihood(data, d)
            manual = sum(
                log(pdf(dist, x) * (1 - (1 - q)^x)) - d.log_prob_recorded
                    for x in data.data
            )
            @test ll ≈ manual atol = 1.0e-10

            # Simulation marks every case in a chain with the same flag.
            rng = StableRNG(11)
            state = simulate(
                ModelSpec(BranchingProcess(off); observation = ChainDetection(q));
                max_cases = 300, rng = rng
            )
            by_chain = Dict{Int, Bool}()
            consistent = true
            for ind in individuals(state)
                is_infected(ind) || continue
                flag = ind.state[:reported]
                if haskey(by_chain, ind.chain_id) && by_chain[ind.chain_id] != flag
                    consistent = false
                else
                    by_chain[ind.chain_id] = flag
                end
            end
            @test consistent

            # Combined with a `Reporting` step, both would write `:reported`.
            rep = Reporting(delay = Dirac(0.0), probability = 0.5, from = ind -> ind.infection_time)
            bad_model = ModelSpec(
                BranchingProcess(off);
                progression = [rep], observation = ChainDetection(q)
            )
            @test_throws ArgumentError simulate(bad_model; rng = StableRNG(3))
            @test_throws ArgumentError loglikelihood(data, bad_model)

            @test_throws ArgumentError ChainDetection(0.0)
            @test_throws ArgumentError ChainDetection(1.1)
        end

        @testset "Per-case observation: simulation decoration" begin
            R, k = 0.6, 0.3
            gt = Gamma(2.0, 2.5)

            # simulate(::Observed) decorates each individual with
            # :reported and :reporting_time so downstream code can filter
            # to observed reports.
            using StableRNGs
            sim_state = simulate(
                ModelSpec(
                    BranchingProcess(NegBin(R, k), gt);
                    progression = _rep(0.6, LogNormal(1.0, 0.4))
                );
                rng = StableRNG(42)
            )
            @test all(haskey(ind.state, :reported) for ind in individuals(sim_state))
            @test all(haskey(ind.state, :reporting_time) for ind in individuals(sim_state))
            @test all(
                ind.state[:reporting_time] >= ind.infection_time
                    for ind in individuals(sim_state) if ind.state[:reported]
            )
        end

        @testset "Composition: BranchingProcess(ClusterMixed) with observation" begin
            k, R = 0.5, 0.8
            data = ChainSizes([1, 1, 2, 3, 1, 4])
            cm = ClusterMixed(Poisson, Gamma(k, R / k))
            mk(p) = ModelSpec(
                BranchingProcess(cm);
                progression = _rep(p)
            )

            # ρ = 1 should equal the bare likelihood.
            ll_full = loglikelihood(data, mk(1.0))
            ll_bare = loglikelihood(data, cm)
            @test ll_full ≈ ll_bare atol = 1.0e-6

            # ρ < 1 reduces the likelihood for small observed sizes.
            ll_partial = loglikelihood(data, mk(0.7))
            @test isfinite(ll_partial)
            @test ll_partial < ll_full

            # Composition also works over the quadrature fallback.
            cm_nb = ClusterMixed(R -> NegBin(R, 0.5), Gamma(2.0, 0.3))
            ll_nb_partial = loglikelihood(
                data,
                ModelSpec(
                    BranchingProcess(cm_nb);
                    progression = _rep(0.7)
                )
            )
            @test isfinite(ll_nb_partial)
        end

        @testset "Sim ↔ analytical consistency" begin
            # Bare NegBin offspring: simulation should match GammaBorel PMF
            bp = BranchingProcess(NegBin(0.6, 0.5), Exponential(5.0))
            emp, ana = sim_analytical_consistent(bp; n_chains = 5000, rng = StableRNG(1))
            for (e, a) in zip(emp, ana)
                @test e ≈ a atol = 0.02
            end

            # ClusterMixed(Poisson, Gamma): simulation should match
            # closed-form PoissonGammaChainSize via dispatch
            k, R = 0.5, 0.6
            cm = ClusterMixed(Poisson, Gamma(k, R / k))
            bp_cm = BranchingProcess(cm, Exponential(5.0))
            emp_cm,
                ana_cm = sim_analytical_consistent(
                bp_cm;
                n_chains = 5000, rng = StableRNG(42)
            )
            for (e, a) in zip(emp_cm, ana_cm)
                @test e ≈ a atol = 0.02
            end

            # BranchingProcess with a `Reporting` step: count the reported
            # cases in each simulated chain, drop chains with none, and
            # compare against the ThinnedChainSize PMF.
            rep_spec = ModelSpec(
                BranchingProcess(NegBin(0.6, 0.5), Exponential(5.0));
                progression = _rep(0.6)
            )
            rep_sizes = Int[]
            for st in simulate(rep_spec, 5000; max_cases = 500, rng = StableRNG(7))
                counts = Dict{Int, Int}()
                for ind in individuals(st)
                    (is_infected(ind) && ind.state[:reported]) || continue
                    counts[ind.chain_id] = get(counts, ind.chain_id, 0) + 1
                end
                append!(rep_sizes, values(counts))
            end
            rep_dist = chain_size_distribution(rep_spec)
            for n in 1:4
                @test mean(==(n), rep_sizes) ≈ pdf(rep_dist, n) atol = 0.02
            end

            # BranchingProcess with a ChainDetection(q): simulate bare, keep
            # whole chains at random with probability growing in size,
            # compare against DetectedChainSize.
            emp_cd,
                ana_cd = sim_analytical_consistent(
                ModelSpec(
                    BranchingProcess(NegBin(0.6, 0.5), Exponential(5.0));
                    observation = ChainDetection(0.4)
                );
                n_chains = 5000, rng = StableRNG(13)
            )
            for (e, a) in zip(emp_cd, ana_cd)
                @test e ≈ a atol = 0.02
            end

            # Verify the per-chain θ invariant: all individuals in a
            # chain share :cluster_theta, and chains with distinct
            # chain_id get independent θ draws (including the
            # n_initial > 1 case where multiple index cases exist).
            model = BranchingProcess(cm, Exponential(5.0))
            states = simulate(model, 500; max_cases = 200, rng = StableRNG(3))
            all_consistent = true
            for s in states
                by_chain = Dict{Int, Float64}()
                for ind in individuals(s)
                    haskey(ind.state, :cluster_theta) || continue
                    θ = ind.state[:cluster_theta]
                    if haskey(by_chain, ind.chain_id) &&
                            by_chain[ind.chain_id] != θ
                        all_consistent = false
                    else
                        by_chain[ind.chain_id] = θ
                    end
                end
            end
            @test all_consistent

            # With n_initial > 1, each index case starts its own chain
            # and samples an independent θ. Collect θs across runs and
            # check they are not all identical (which would indicate
            # incorrect inheritance).
            states_multi = simulate(
                model, 200;
                max_cases = 50, n_initial = 3,
                rng = StableRNG(5)
            )
            thetas = Float64[]
            for s in states_multi
                seen_chains = Set{Int}()
                for ind in individuals(s)
                    ind.chain_id in seen_chains && continue
                    haskey(ind.state, :cluster_theta) || continue
                    push!(thetas, ind.state[:cluster_theta])
                    push!(seen_chains, ind.chain_id)
                end
            end
            @test length(thetas) > 1
            @test length(unique(thetas)) > 1
        end
    end

    @testset "ChainSizeClasses" begin
        @testset "Construction validates bounds" begin
            @test_throws ArgumentError ChainSizeClasses(Int[], Float64[], Int[])
            @test_throws ArgumentError ChainSizeClasses([1, 2], [1], [1, 2])
            @test_throws ArgumentError ChainSizeClasses([1, 2], [1, 2], [1])
            @test_throws ArgumentError ChainSizeClasses([0], [1], [1])
            @test_throws ArgumentError ChainSizeClasses([1], [1], [-1])
            @test_throws ArgumentError ChainSizeClasses([2], [1], [1])
            @test_throws ArgumentError ChainSizeClasses([1], [1.5], [1])
            @test_throws ArgumentError ChainSizeClasses([1, 1], [1, 5], [10, 3])
            @test_throws ArgumentError ChainSizeClasses([5, 1], [10, 5], [3, 10])
            @test ChainSizeClasses([1], [Inf], [1]) isa ChainSizeClasses
        end

        @testset "Matches the sum of exact probabilities" begin
            d = chain_size_distribution(NegBin(0.5, 0.3))
            data = ChainSizeClasses([1, 2, 10], [1, 9, Inf], [120, 40, 5])
            manual = 120 * logpdf(d, 1) +
                40 * log(sum(pdf(d, n) for n in 2:9)) +
                5 * logccdf(d, 9)
            @test loglikelihood(data, NegBin(0.5, 0.3)) ≈ manual
            @test loglikelihood(data, d) ≈ manual
        end

        @testset "Compact form of exact data matches ChainSizes" begin
            sizes = [1, 1, 3, 1, 5]
            exact_ll = loglikelihood(ChainSizes(sizes), NegBin(0.8, 0.5))
            compact_ll = loglikelihood(ChainSizeClasses(sizes), NegBin(0.8, 0.5))
            @test compact_ll ≈ exact_ll
        end

        @testset "Classes with zero counts contribute nothing" begin
            d = NegBin(0.8, 0.5)
            with_zero = ChainSizeClasses([1, 2, 5], [1, 4, Inf], [10, 0, 3])
            without = ChainSizeClasses([1, 5], [1, Inf], [10, 3])
            @test loglikelihood(with_zero, d) ≈ loglikelihood(without, d)
        end

        @testset "ClusterMixed dispatch" begin
            o = ClusterMixed(Poisson, Gamma(2.0, 0.4))
            data = ChainSizeClasses([1, 2, 10], [1, 9, Inf], [120, 40, 5])
            d = chain_size_distribution(o)
            @test loglikelihood(data, o) ≈ loglikelihood(data, d)
        end
    end

    @testset "Chain length likelihood" begin
        @testset "Poisson offspring" begin
            ll = loglikelihood(ChainLengths([0, 1, 0, 2, 1]), Poisson(0.5))
            @test isfinite(ll)
        end

        @testset "Poisson length-0 uses the PGF, not the Geometric law" begin
            # For Poisson(λ) offspring P(length = 0) = P(0 offspring) = exp(−λ),
            # which the earlier Geometric form (1 − λ) got wrong.
            λ = 0.5
            ll0 = loglikelihood(ChainLengths([0]), Poisson(λ))
            @test ll0 ≈ -λ atol = 1.0e-12          # log(exp(−λ))
            @test !isapprox(ll0, log(1 - λ); atol = 1.0e-3)
            # Consistency: exp of the per-length log-probabilities forms a
            # normalised, non-negative distribution over lengths 0…N.
            probs = [exp(loglikelihood(ChainLengths([n]), Poisson(λ))) for n in 0:40]
            @test all(≥(0), probs)
            @test sum(probs) ≈ 1.0 atol = 1.0e-6
        end

        @testset "NegBin offspring" begin
            ll = loglikelihood(ChainLengths([0, 1, 0, 2, 1]), NegBin(0.8, 0.5))
            @test isfinite(ll)
        end

        @testset "n_initial raises the single-seed CDF to its power" begin
            # A cluster with n_initial independent seeds has the length of
            # the longest of n_initial single-seed chains, so each seed
            # must independently have no offspring for the cluster's length
            # to be 0: P(length = 0) = exp(−λ)^n_initial.
            λ = 0.8
            ll1 = loglikelihood(ChainLengths([0]), Poisson(λ); n_initial = 1)
            ll2 = loglikelihood(ChainLengths([0]), Poisson(λ); n_initial = 2)
            @test ll1 ≈ -λ atol = 1.0e-12
            @test ll2 ≈ -2λ atol = 1.0e-12

            # The analytical path through a model honours n_initial too.
            bp = BranchingProcess(Poisson(λ))
            @test loglikelihood(ChainLengths([0]), bp; n_initial = 1) ≈ ll1
            @test loglikelihood(ChainLengths([0]), bp; n_initial = 2) ≈ ll2

            # Still a normalised distribution over lengths for n_initial > 1.
            # Cubing the CDF thickens the tail relative to a single seed, so
            # the cutoff must extend further than it does for n_initial = 1.
            probs = [
                exp(loglikelihood(ChainLengths([n]), Poisson(λ); n_initial = 3))
                    for n in 0:100
            ]
            @test all(≥(0), probs)
            @test sum(probs) ≈ 1.0 atol = 1.0e-6
        end

        @testset "Simulated chain length stops on generations, not cases" begin
            model = ModelSpec(
                BranchingProcess(NegativeBinomial(0.5, 0.5 / (0.5 + 0.9)), Gamma(2.0, 2.5));
                interventions = [Isolation(delay = 100.0, duration = Inf)],
                attributes = clinical_presentation(incubation_period = Gamma(2.0, 2.5))
            )
            data = ChainLengths([6, 8, 10])
            @test_throws ArgumentError loglikelihood(data, model; max_cases = 25)
            ll(gens) = loglikelihood(
                data, model; n_sim = 20_000, max_generations = gens, rng = StableRNG(1)
            )
            # A tighter generation limit censors more runs but stays close to
            # the uncensored value, without dropping probability mass.
            @test abs(ll(12) - ll(100)) < 0.5
        end

        @testset "Simulated chain length of a supercritical model stays bounded" begin
            # With R above 1 and no cap on cases, runs would grow without
            # limit. The internal safety stop censors them at the length
            # reached, and the call returns.
            model = ModelSpec(
                BranchingProcess(Poisson(2.0), Exponential(1.0));
                interventions = [Isolation(delay = 100.0, duration = Inf)],
                attributes = clinical_presentation(incubation_period = Gamma(2.0, 2.5))
            )
            ll = loglikelihood(
                ChainLengths([3, 5]), model; n_sim = 5, rng = StableRNG(1)
            )
            @test ll isa Real
            @test !isnan(ll)
        end

        @testset "_empirical_ll with censored_at_value" begin
            f = EpiBranch._empirical_ll
            sim = [1, 2, 2, 3, 3]
            cens = [false, false, false, true, true]
            # Hazards (events + 1) / (at risk + 2): 2/7, 3/6, 1/4 for values 1-3.
            # P(X = 2) = 1/2 * 5/7.
            @test f([2], sim; min_val = 1, censored = cens, censored_at_value = true) ≈
                log(5 / 14)
            # An observation below the minimum value has no support.
            @test f([0], sim; min_val = 1, censored = cens, censored_at_value = true) == -Inf
            # prob_concluded at 1 and 0 reduce to the point mass and right tail.
            lc = f([2], sim; min_val = 1, censored = cens, censored_at_value = true)
            @test f(
                [2], sim; min_val = 1, censored = cens, censored_at_value = true,
                prob_concluded = [1.0]
            ) ≈ lc
            tail = f(
                [2], sim; min_val = 1, censored = cens, censored_at_value = true,
                prob_concluded = [0.0]
            )
            @test tail ≈ log(5 / 7)
            mix = f(
                [2], sim; min_val = 1, censored = cens, censored_at_value = true,
                prob_concluded = [0.5]
            )
            @test mix ≈ log(0.5 * exp(lc) + 0.5 * exp(tail))
            @test_throws ArgumentError f(
                [2], sim; min_val = 1, censored = cens, censored_at_value = true,
                prob_concluded = [1.5]
            )
        end

        @testset "_empirical_ll censored at value has a geometric tail" begin
            # Lengths drawn from the exact Poisson(0.9) law and censored at 25:
            # lengths past the cap are scored by the fitted tail, not at the
            # smoothing prior, and should match the exact log pmf.
            d = chain_length_distribution(BranchingProcess(Poisson(0.9)))
            rng = StableRNG(1)
            cdf = cumsum([pdf(d, k) for k in 0:3000])
            cap = 25
            draws = [min(searchsortedfirst(cdf, rand(rng)) - 1, cap) for _ in 1:5000]
            cens = Vector{Bool}(draws .>= cap)
            for x in (30, 40, 60, 100)
                ll = EpiBranch._empirical_ll(
                    [x], draws; censored = cens, censored_at_value = true
                )
                @test ll ≈ logpdf(d, x) atol = 0.3
            end
        end

        @testset "Non-positive n_initial throws" begin
            @test_throws ArgumentError loglikelihood(
                ChainLengths([0]), Poisson(0.8); n_initial = 0
            )
            @test_throws ArgumentError loglikelihood(
                ChainLengths([0]), NegBin(0.8, 0.5); n_initial = -1
            )

            # Dispatching through a model must still throw here,
            # rather than falling back to simulation and swallowing the error.
            @test_throws ArgumentError loglikelihood(
                ChainLengths([0]), BranchingProcess(Poisson(0.8)); n_initial = 0
            )
        end

        @testset "Supercritical throws" begin
            @test_throws ArgumentError loglikelihood(ChainLengths([1, 2]), Poisson(1.5))
            @test_throws ArgumentError loglikelihood(ChainLengths([1, 2]), NegBin(1.5, 0.5))
        end

        @testset "A Reporting step rejects ChainLengths" begin
            # Per-case reporting doesn't cleanly transform chain length.
            # Raise a clear error rather than routing through an undefined
            # simulate path.
            @test_throws ArgumentError loglikelihood(
                ChainLengths([0, 1]),
                ModelSpec(
                    BranchingProcess(Poisson(0.5), Exponential(5.0));
                    progression = _rep(0.7)
                )
            )
        end
    end

    @testset "Simulation-based chain size likelihood" begin
        @testset "Basic evaluation" begin
            model = BranchingProcess(Poisson(0.5), Exponential(5.0))
            ll = loglikelihood(ChainSizes([1, 1, 2, 1, 3]), model; n_sim = 5000, rng = StableRNG(42))
            @test isfinite(ll)
            @test ll < 0.0
        end

        @testset "max_cases/max_generations defaults stay off for a fixed-population model" begin
            # A fixed-population model's extinction race leaves
            # max_cases and max_generations off by default, so fitting must
            # build SimOpts through the same path as `simulate` rather than
            # straight from the keywords, which would reimpose those defaults
            # as a hard cap.
            prog = [Transition(:recovered; rate = 1.0, terminal = true)]
            model = ModelSpec(
                HomogeneousProcess(; transmission_rate = 50.0, population_size = 10_050);
                progression = prog
            )
            data = ChainSizes([10_050])
            ll_default = loglikelihood(data, model; n_sim = 1, rng = StableRNG(1))
            ll_uncapped = loglikelihood(
                data, model; n_sim = 1, stopping_rules = [Extinction()], rng = StableRNG(1)
            )
            @test ll_default == ll_uncapped
        end

        @testset "Consistent with analytical for Poisson" begin
            data = ChainSizes([1, 1, 1, 2, 1])
            ll_analytical = loglikelihood(data, Poisson(0.5))
            model = BranchingProcess(Poisson(0.5), Exponential(5.0))
            ll_simulated = loglikelihood(data, model; n_sim = 10_000, rng = StableRNG(42))
            @test abs(ll_analytical - ll_simulated) < 1.0
        end

        @testset "Fast path catches ClusterMixed analytical" begin
            # BranchingProcess(ClusterMixed(...)) should route to the
            # analytical closed form via the generic kwarg method, not
            # fall through to simulation.
            k, R = 0.5, 0.6
            cm = ClusterMixed(Poisson, Gamma(k, R / k))
            model = BranchingProcess(cm, Exponential(5.0))
            data = ChainSizes([1, 1, 2, 3])
            ll_fast = loglikelihood(data, model; n_sim = 100, rng = StableRNG(1))
            ll_direct = loglikelihood(data, cm)
            @test ll_fast ≈ ll_direct atol = 1.0e-8
        end

        @testset "With interventions" begin
            iso = Isolation(delay = Exponential(1.0), duration = Inf)
            ll = loglikelihood(
                ChainSizes([1, 1, 2, 1]),
                ModelSpec(
                    BranchingProcess(Poisson(2.0), Exponential(5.0));
                    interventions = [iso],
                    attributes = clinical_presentation(
                        incubation_period = LogNormal(1.5, 0.5)
                    )
                );
                max_cases = 500,
                n_sim = 500,
                rng = StableRNG(42)
            )
            @test isfinite(ll)
        end

        @testset "Observed sim path with interventions" begin
            # The generic sim fallback must not access model.offspring, which
            # the Observed wrapper does not have. The intervention path
            # simulates the wrapped process, thins chain sizes per case, and
            # compares.
            iso = Isolation(delay = Exponential(1.0), duration = Inf)
            ll = loglikelihood(
                ChainSizes([1, 1, 2, 1]),
                ModelSpec(
                    BranchingProcess(Poisson(2.0), Exponential(5.0));
                    progression = _rep(0.7),
                    interventions = [iso],
                    attributes = clinical_presentation(
                        incubation_period = LogNormal(1.5, 0.5)
                    )
                );
                max_cases = 500,
                n_sim = 500,
                rng = StableRNG(42)
            )
            @test isfinite(ll)
        end

        @testset "Simulated chain-size likelihood is not biased by unreached sizes" begin
            # Simulated sizes drawn from the exact law at each R: the
            # estimate has to sit inside the exact likelihood's 95% interval
            # even though the largest observed sizes are beyond the draws.
            data = ChainSizes(rand(StableRNG(51), chain_size_distribution(NegBin(0.85, 0.5)), 300))
            grid = 0.6:0.02:0.95
            exact = [loglikelihood(data, NegBin(R, 0.5)) for R in grid]
            lo, hi = extrema(grid[exact .>= maximum(exact) - 1.92])
            rng = StableRNG(9)
            sim = map(grid) do R
                draws = rand(rng, chain_size_distribution(NegBin(R, 0.5)), 1000)
                EpiBranch._empirical_ll(data.data, draws; min_val = 1)
            end
            @test lo <= grid[argmax(sim)] <= hi
            # An observed size beyond every simulated size still scores
            # according to the parameter.
            small = [1, 1, 2, 1, 3, 1, 2, 1]
            ll_low = EpiBranch._empirical_ll([40], small; min_val = 1)
            ll_high = EpiBranch._empirical_ll([40], [small; 30; 35]; min_val = 1)
            @test isfinite(ll_low) && ll_high > ll_low
        end

        @testset "MinimumSize falls through to the simulation path" begin
            # With interventions present the likelihood is empirical, and the
            # observation has to drop the simulated clusters below its minimum
            # there as well, so both paths condition the same way.
            iso = Isolation(delay = Exponential(1.0), duration = Inf)
            ll = loglikelihood(
                ChainSizes([2, 3, 2]),
                ModelSpec(
                    BranchingProcess(Poisson(1.5), Exponential(5.0));
                    interventions = [iso],
                    observation = MinimumSize(2),
                    attributes = clinical_presentation(
                        incubation_period = LogNormal(1.5, 0.5)
                    )
                );
                max_cases = 500,
                n_sim = 2000,
                rng = StableRNG(42)
            )
            @test isfinite(ll)
        end

        @testset "MinimumSize on the simulation path conditions on the summed cluster" begin
            # Two seeds, each chain capped at size 1 by zero offspring, so a
            # simulated cluster is always 1 + 1 = 2: below `min_size` per
            # seed chain, but at it once the seeds are summed.
            iso = Isolation(delay = Dirac(1000.0), duration = Inf)
            ll = loglikelihood(
                ChainSizes([2]; seeds = [2]),
                ModelSpec(
                    BranchingProcess(Poisson(0.0), Exponential(5.0));
                    interventions = [iso],
                    observation = MinimumSize(2),
                    attributes = clinical_presentation(incubation_period = Dirac(0.2))
                );
                max_cases = 50,
                n_sim = 100,
                rng = StableRNG(42)
            )
            @test isfinite(ll)
        end

        @testset "ChainDetection falls through to the simulation path" begin
            # With interventions present, the same whole-chain draw the
            # closed form uses has to come from the simulated chains instead.
            iso = Isolation(delay = Exponential(1.0), duration = Inf)
            ll = loglikelihood(
                ChainSizes([2, 3, 2]),
                ModelSpec(
                    BranchingProcess(Poisson(1.5), Exponential(5.0));
                    interventions = [iso],
                    observation = ChainDetection(0.5),
                    attributes = clinical_presentation(
                        incubation_period = LogNormal(1.5, 0.5)
                    )
                );
                max_cases = 500,
                n_sim = 2000,
                rng = StableRNG(42)
            )
            @test isfinite(ll)
        end

        @testset "A Reporting step thins the simulated chain sizes too" begin
            # With interventions present (forcing the simulation path), a
            # `Reporting` step in `progression` must still thin the chain
            # sizes, not count every infected case as perfectly detected.
            iso = Isolation(delay = Exponential(1.0), duration = Inf)
            clinical = CLINICAL
            mk(progression) = ModelSpec(
                BranchingProcess(NegBin(1.5, 0.5), Exponential(5.0));
                progression, interventions = [iso], attributes = clinical
            )
            rep = Reporting(
                delay = Dirac(0.0), probability = 0.4, from = ind -> ind.infection_time
            )
            data = ChainSizes([1, 1, 2, 1, 3])
            ll_reported = loglikelihood(
                data, mk([rep]); max_cases = 300, n_sim = 3000, rng = StableRNG(42)
            )
            ll_full = loglikelihood(
                data, mk(AbstractClinicalTransition[]);
                max_cases = 300, n_sim = 3000, rng = StableRNG(42)
            )
            @test isfinite(ll_reported)
            @test ll_reported != ll_full

            # Simulated chains under `Reporting` count only `:reported` cases.
            state = simulate(mk([rep]); max_cases = 300, rng = StableRNG(7))
            sizes = EpiBranch._sim_chain_sizes(state, EpiBranch.NoObservation(), [rep])
            counts = Dict{Int, Int}()
            for ind in individuals(state)
                (is_infected(ind) && ind.state[:reported]) || continue
                counts[ind.chain_id] = get(counts, ind.chain_id, 0) + 1
            end
            @test sort(sizes) == sort(collect(values(counts)))
        end

        @testset "Honours seeds" begin
            # Each simulation must draw `seeds` index cases, not one, or a
            # 3-seed cluster's observed size is scored as if it were a
            # single-seed chain. A 3-seed cluster reaching a given total size needs
            # far less onward transmission than a single-seed chain reaching
            # the same size. The two must differ, and the multi-seed reading
            # must be the more probable one.
            iso = Isolation(delay = Exponential(2.0), duration = 7.0)
            spec = ModelSpec(
                BranchingProcess(Poisson(0.5), Exponential(5.0));
                interventions = [iso],
                attributes = clinical_presentation(incubation_period = LogNormal(1.0, 0.3))
            )
            sizes = [3, 4, 5]
            one_seed = ChainSizes(sizes)
            three_seeds = ChainSizes(sizes; seeds = [3, 3, 3])
            ll_one = loglikelihood(one_seed, spec; n_sim = 20_000, rng = StableRNG(1))
            ll_three = loglikelihood(three_seeds, spec; n_sim = 20_000, rng = StableRNG(1))
            @test isfinite(ll_one)
            @test isfinite(ll_three)
            @test ll_three > ll_one

            # n_initial no longer stands in as a substitute for seeds: the
            # number of index cases per simulated cluster comes from
            # `data.seeds` alone.
            @test_throws MethodError loglikelihood(
                three_seeds, spec; n_initial = 3, n_sim = 100
            )
        end

        @testset "prob_concluded is accepted under interventions" begin
            iso = Isolation(delay = Exponential(2.0), duration = 7.0)
            spec = ModelSpec(
                BranchingProcess(Poisson(0.5), Exponential(5.0));
                interventions = [iso],
                attributes = clinical_presentation(incubation_period = LogNormal(1.0, 0.3))
            )
            data = ChainSizes([3, 4, 5])
            ll_concluded = loglikelihood(data, spec; n_sim = 20_000, rng = StableRNG(1))
            ll_mixed = loglikelihood(
                data, spec; prob_concluded = [1.0, 0.5, 0.5],
                n_sim = 20_000, rng = StableRNG(1)
            )
            @test isfinite(ll_mixed)
            # Mixing in P(X ≥ x), a superset of P(X = x), can only raise the
            # per-cluster likelihood relative to treating every cluster as
            # concluded.
            @test ll_mixed >= ll_concluded

            @test_throws ArgumentError loglikelihood(
                data, spec; prob_concluded = [0.5, 0.5], n_sim = 100
            )
        end
    end

    @testset "Simulation-based chain length likelihood" begin
        @testset "Basic evaluation" begin
            model = BranchingProcess(Poisson(0.5), Exponential(5.0))
            ll = loglikelihood(ChainLengths([0, 1, 0, 2, 1]), model; n_sim = 5000, rng = StableRNG(42))
            @test isfinite(ll)
            @test ll < 0.0
        end

        @testset "max_cases/max_generations defaults stay off for a fixed-population model" begin
            prog = [Transition(:recovered; rate = 1.0, terminal = true)]
            model = ModelSpec(
                HomogeneousProcess(; transmission_rate = 50.0, population_size = 10_050);
                progression = prog
            )
            data = ChainLengths([10])
            ll_default = loglikelihood(data, model; n_sim = 1, rng = StableRNG(1))
            ll_uncapped = loglikelihood(
                data, model; n_sim = 1, stopping_rules = [Extinction()], rng = StableRNG(1)
            )
            @test ll_default == ll_uncapped
        end

        @testset "n_initial combines seeds into the longest chain" begin
            # Interventions force the simulation path. Each simulated outbreak
            # must contribute one cluster length, the longest of its
            # n_initial seeded chains, not each seed's own chain length as a
            # separate observation, which would make the sim path match the
            # single-seed length distribution regardless of n_initial.
            iso = Isolation(delay = Exponential(2.0), duration = 7.0)
            spec = ModelSpec(
                BranchingProcess(Poisson(0.5), Exponential(5.0));
                interventions = [iso],
                attributes = clinical_presentation(incubation_period = LogNormal(1.0, 0.3))
            )
            data = ChainLengths([5])
            ll_one = loglikelihood(
                data, spec; n_initial = 1, n_sim = 20_000, rng = StableRNG(1)
            )
            ll_many = loglikelihood(
                data, spec; n_initial = 5, n_sim = 20_000, rng = StableRNG(1)
            )
            @test isfinite(ll_one)
            @test isfinite(ll_many)
            @test ll_many > ll_one
        end
    end

    @testset "Proportion transmission (superspreading)" begin
        @testset "Basic 80/20" begin
            # With high R and low k, top 20% should cause most transmission
            prop = proportion_transmission(2.5, 0.16; prop_cases = 0.2)
            @test 0.0 < prop < 1.0
            @test prop > 0.5  # high overdispersion → top 20% cause > 50%
        end

        @testset "No overdispersion → more equal" begin
            # High k means little overdispersion
            prop_low_k = proportion_transmission(2.0, 0.1; prop_cases = 0.2)
            prop_high_k = proportion_transmission(2.0, 100.0; prop_cases = 0.2)
            # Lower k → more unequal → top 20% cause more
            @test prop_low_k > prop_high_k
        end

        @testset "Argument validation" begin
            @test_throws ArgumentError proportion_transmission(-1.0, 0.5)
            @test_throws ArgumentError proportion_transmission(2.0, -0.5)
            @test_throws ArgumentError proportion_transmission(2.0, 0.5; prop_cases = 0.0)
            @test_throws ArgumentError proportion_transmission(2.0, 0.5; prop_cases = 1.0)
        end

        @testset "Depends only on k, not R (scale-invariant)" begin
            # The Lorenz curve of Gamma(k, R/k) is scale-invariant in the mean,
            # so R does not affect the result — documented, not a bug.
            @test proportion_transmission(0.5, 0.3) == proportion_transmission(100.0, 0.3)
        end

        @testset "Known approximate values" begin
            # For k → ∞ (Poisson limit), distribution is nearly uniform
            # Top 20% should cause ≈ 20% of transmission
            prop = proportion_transmission(2.0, 1000.0; prop_cases = 0.2)
            @test prop ≈ 0.2 atol = 0.05
        end
    end

    @testset "Proportion of cases responsible for transmission" begin
        @testset "Individual-R version inverts proportion_transmission" begin
            R, k = 2.5, 0.4
            q = proportion_cases_individual(R, k; prop_transmission = 0.8)
            @test 0.0 < q < 1.0
            @test proportion_transmission(R, k; prop_cases = q) ≈ 0.8 atol = 1.0e-8
        end

        @testset "Individual-R version depends only on k" begin
            @test proportion_cases_individual(0.5, 0.3) ==
                proportion_cases_individual(100.0, 0.3)
        end

        @testset "No overdispersion → proportion of cases ≈ proportion of transmission" begin
            # For k → ∞ the Lorenz curve is the diagonal, so the top q
            # fraction of cases causes ≈ q of transmission.
            q = proportion_cases_individual(2.0, 1000.0; prop_transmission = 0.8)
            @test q ≈ 0.8 atol = 0.05
        end

        @testset "Individual-R argument validation" begin
            @test_throws ArgumentError proportion_cases_individual(-1.0, 0.5)
            @test_throws ArgumentError proportion_cases_individual(2.0, -0.5)
            @test_throws ArgumentError proportion_cases_individual(2.0, 0.5; prop_transmission = 0.0)
            @test_throws ArgumentError proportion_cases_individual(2.0, 0.5; prop_transmission = 1.0)
        end

        @testset "Individual-R distribution and model dispatch" begin
            d = NegBin(2.5, 0.16)
            @test proportion_cases_individual(d) ≈ proportion_cases_individual(2.5, 0.16)
            @test proportion_cases_individual(Poisson(2.0); prop_transmission = 0.8) ≈
                proportion_cases_individual(2.0, 1.0e6; prop_transmission = 0.8)
            @test_throws ArgumentError proportion_cases_individual(Gamma(2.0, 1.0))

            model = BranchingProcess(NegBin(2.5, 0.16))
            @test proportion_cases_individual(model) ≈ proportion_cases_individual(d)
        end

        @testset "Realised-offspring version: basic sanity" begin
            q = proportion_cases_offspring(2.5, 0.4; prop_transmission = 0.8)
            @test 0.0 < q < 1.0
        end

        @testset "Realised-offspring version: lower k concentrates transmission" begin
            q_low_k = proportion_cases_offspring(2.0, 0.1; prop_transmission = 0.8)
            q_high_k = proportion_cases_offspring(2.0, 10.0; prop_transmission = 0.8)
            @test q_low_k < q_high_k
        end

        @testset "Realised-offspring version works for any discrete offspring law" begin
            # Not restricted to NegativeBinomial/Poisson, unlike the
            # individual-R version.
            q_geom = proportion_cases_offspring(Geometric(0.4); prop_transmission = 0.8)
            @test 0.0 < q_geom < 1.0

            q_pois = proportion_cases_offspring(Poisson(2.0); prop_transmission = 0.8)
            @test 0.0 < q_pois < 1.0
        end

        @testset "Realised-offspring version requires a finite mean" begin
            @test_throws ArgumentError proportion_cases_offspring(PoissonGammaChainSize(0.5, 0.8))
        end

        @testset "Realised-offspring argument validation" begin
            @test_throws ArgumentError proportion_cases_offspring(-1.0, 0.5)
            @test_throws ArgumentError proportion_cases_offspring(2.0, -0.5)
            @test_throws ArgumentError proportion_cases_offspring(2.0, 0.5; prop_transmission = 0.0)
            @test_throws ArgumentError proportion_cases_offspring(2.0, 0.5; prop_transmission = 1.0)
        end

        @testset "Realised-offspring model dispatch" begin
            model = BranchingProcess(NegBin(2.5, 0.16))
            @test proportion_cases_offspring(model) ≈ proportion_cases_offspring(2.5, 0.16)
        end

        @testset "The two versions differ substantially" begin
            # This is the point of the issue: the continuous individual-R
            # approximation and the realised, integer offspring counts
            # answer different questions and should not be conflated.
            R, k = 2.5, 0.4
            q_individual = proportion_cases_individual(R, k; prop_transmission = 0.8)
            q_offspring = proportion_cases_offspring(R, k; prop_transmission = 0.8)
            @test abs(q_individual - q_offspring) > 0.01
        end
    end

    @testset "Proportion cluster size" begin
        @testset "High overdispersion concentrates cases" begin
            # k=0.1 → most cases from large clusters
            prop = proportion_cluster_size(2.0, 0.1; cluster_size = 5)
            @test 0.0 < prop < 1.0
            @test prop > 0.5
        end

        @testset "Low overdispersion spreads cases" begin
            prop_low_k = proportion_cluster_size(2.0, 0.1; cluster_size = 5)
            prop_high_k = proportion_cluster_size(2.0, 10.0; cluster_size = 5)
            @test prop_low_k > prop_high_k
        end

        @testset "cluster_size=1 captures everything" begin
            prop = proportion_cluster_size(2.0, 0.5; cluster_size = 1)
            @test prop ≈ 1.0 atol = 1.0e-6
        end
    end

    @testset "Containment probability" begin
        @testset "Subcritical always contained" begin
            @test probability_contain(0.5, 0.5) == 1.0
        end

        @testset "Supercritical partially contained" begin
            p = probability_contain(2.0, 0.5)
            @test 0.0 < p < 1.0
        end

        @testset "Matches extinction_probability for defaults" begin
            q = extinction_probability(2.0, 0.5)
            p = probability_contain(2.0, 0.5)
            @test p ≈ q atol = 1.0e-8
        end

        @testset "Matches extinction_probability across k, including Inf" begin
            for R in (1.5, 2.0, 5.0), k in (0.1, 1.0, 100.0, 1.0e8, 1.0e12, Inf)
                @test probability_contain(R, k) ≈ extinction_probability(R, k) atol = 1.0e-9
                @test probability_contain(R, k; n_initial = 3) ≈
                    extinction_probability(R, k; n_initial = 3) atol = 1.0e-9
            end
            @test probability_contain(2.0, Inf) ≈ probability_contain(Poisson(2.0)) atol = 1.0e-9
            @test probability_contain(2.0, Inf; ind_control = 0.3, pop_control = 0.2) ≈
                probability_contain(Poisson(2.0); ind_control = 0.3, pop_control = 0.2)
        end

        @testset "Multiple introductions reduce containment" begin
            p1 = probability_contain(2.0, 0.5; n_initial = 1)
            p5 = probability_contain(2.0, 0.5; n_initial = 5)
            @test p5 < p1
            @test p5 ≈ p1^5 atol = 1.0e-8
        end

        @testset "Population control increases containment" begin
            p_none = probability_contain(2.0, 0.5; pop_control = 0.0)
            p_half = probability_contain(2.0, 0.5; pop_control = 0.5)
            @test p_half > p_none
        end

        @testset "Individual control increases containment" begin
            p_none = probability_contain(2.0, 0.5; ind_control = 0.0)
            p_half = probability_contain(2.0, 0.5; ind_control = 0.5)
            @test p_half > p_none
        end

        @testset "Full control → certain containment" begin
            @test probability_contain(5.0, 0.1; pop_control = 0.9) ≈ 1.0 atol = 1.0e-6
        end

        @testset "Poisson uses its own generating function" begin
            d = Poisson(2.5)
            @test probability_contain(d) ≈ extinction_probability(d) atol = 1.0e-12
            # Thinning a Poisson law gives Poisson with the reduced mean.
            @test probability_contain(d; pop_control = 0.4) ≈
                extinction_probability(Poisson(1.5)) atol = 1.0e-12
            @test probability_contain(d; pop_control = 0.8) == 1.0
        end
    end

    @testset "GeneratingFunctionOffspring" begin
        @testset "Built from a pgf matches the law it stands for" begin
            # A NegBin(2.0, 0.5) written out as its own pgf, rather than
            # reached through the NegativeBinomial methods.
            R, k = 2.0, 0.5
            nb = NegBin(R, k)
            law = GeneratingFunctionOffspring(s -> EpiBranch._pgf(nb, s), R)
            @test extinction_probability(law) ≈ extinction_probability(nb) atol = 1.0e-10
            @test probability_contain(law; ind_control = 0.3) ≈
                probability_contain(nb; ind_control = 0.3) atol = 1.0e-10
            @test reproduction_number(law) == R
        end

        @testset "Built from a pmf matches the distribution it sums" begin
            d = Poisson(0.9)
            pmf = [pdf(d, n) for n in 0:200]
            law = GeneratingFunctionOffspring(pmf)
            @test reproduction_number(law) ≈ mean(d) atol = 1.0e-8
            @test extinction_probability(law) ≈ extinction_probability(d) atol = 1.0e-8
        end

        @testset "chain_size_distribution needs a pmf, not a bare pgf" begin
            # The issue's reproduction: a GeneratingFunctionOffspring built
            # from a pmf had no chain_size_distribution at all.
            nb = NegBin(2.0, 0.1)
            law = GeneratingFunctionOffspring([pdf(nb, k) for k in 0:500])
            @test extinction_probability(law) ≈ 0.8904 atol = 1.0e-4

            d = chain_size_distribution(law)
            base = chain_size_distribution(nb)
            for n in 1:8
                @test pdf(d, n) ≈ pdf(base, n) atol = 1.0e-8
            end

            # A law given only as a bare pgf has no case-by-case
            # probabilities to read, and refuses rather than erroring on
            # indexing into `nothing`.
            bare = GeneratingFunctionOffspring(s -> EpiBranch._pgf(nb, s), reproduction_number(nb))
            @test_throws r"built from its probability mass function" chain_size_distribution(bare)
            @test_throws r"built from its probability mass function" pdf(bare, 3)
        end

        @testset "Subcritical mean skips the fixed-point iteration" begin
            law = GeneratingFunctionOffspring(s -> s, 1.0)
            @test extinction_probability(law) == 1.0
            @test probability_contain(law; pop_control = 0.6) == 1.0
        end

        @testset "Iteration stopped early warns and returns an iterate" begin
            # Same supercritical law as the pgf test above, but with too few
            # iterations to reach the fixed point: both functions warn and
            # return their last iterate rather than the converged root.
            R, k = 2.0, 0.5
            nb = NegBin(R, k)
            law = GeneratingFunctionOffspring(s -> EpiBranch._pgf(nb, s), R)

            early = @test_logs (:warn, r"without converging") match_mode = :any extinction_probability(
                law; max_iter = 2
            )
            @test 0 < early < extinction_probability(law)

            early_contain = @test_logs (:warn, r"without converging") match_mode = :any probability_contain(
                law; ind_control = 0.3, max_iter = 2
            )
            @test 0 < early_contain < probability_contain(law; ind_control = 0.3)
        end
    end

    @testset "Isolation's analytic offspring effect" begin
        # The offspring law's mean under isolation, cross-checked against a
        # hand-derived closed form rather than the package's own
        # `_closed_form_expectation`: with a Gamma-distributed incubation
        # period, a fixed delay and an exponential generation time, every
        # expectation here reduces to the Gamma moment generating function,
        # `mgf(c) = E[exp(-(a + c) / θ)] = exp(-c / θ) * (1 + β / θ)^(-α)`
        # for incubation `a ~ Gamma(α, β)` and generation time mean `θ`, so
        # `E[F_g(a + c)] = 1 - mgf(c)`.
        function direct_keep_mean(α, β, θ, d0, ε, D)
            mgf(c) = exp(-c / θ) * (1.0 + β / θ)^(-α)
            isfinite(D) || return (1.0 - mgf(d0)) + ε * mgf(d0)
            return (1.0 - mgf(d0)) + ε * (mgf(d0) - mgf(d0 + D)) + mgf(d0 + D)
        end

        @testset "Matches a hand-derived closed-form mean" begin
            α, β, θ, d0 = 2.0, 1.5, 5.0, 1.5
            offspring = NegBin(2.0, 0.5)
            gt = Exponential(θ)
            incubation = Gamma(α, β)
            iso = Isolation(
                delay = d0, duration = 7.0,
                post_isolation_transmission = 0.2
            )
            spec = ModelSpec(
                BranchingProcess(offspring, gt); interventions = [iso],
                attributes = clinical_presentation(incubation_period = incubation)
            )
            law = EpiBranch.analytic_offspring_effect(iso, offspring, spec)

            keep_mean = direct_keep_mean(α, β, θ, d0, 0.2, 7.0)
            @test EpiBranch._law_mean(law) ≈ keep_mean * mean(offspring) atol = 1.0e-8

            # A generating function is 1 at s = 1 (total probability), and
            # thinning can only raise the chance of no secondary cases.
            @test EpiBranch._pgf(law, 1.0) ≈ 1.0 atol = 1.0e-8
            @test EpiBranch._pgf(law, 0.0) >= EpiBranch._pgf(offspring, 0.0)

            # Isolation can only make extinction at least as likely.
            bare_spec = ModelSpec(BranchingProcess(offspring, gt))
            @test extinction_probability(spec) >= extinction_probability(bare_spec)
        end

        @testset "A calendar scaling the window's kernel is refused" begin
            # Isolation's analytic effect reads the window's kernel
            # directly, with no way to apply a schedule scaling it, so this
            # must be refused rather than silently read as the bare kernel:
            # here through `extinction_probability`, one of several routes
            # that apply `analytic_offspring_effect` to an offspring law.
            offspring = NegBin(2.0, 0.5)
            iso = Isolation(delay = 1.5, duration = 7.0)
            scheduled_spec = ModelSpec(
                BranchingProcess(
                    Infectiousness(
                        offspring; kernel = Exponential(5.0),
                        calendar = Steps([5.0], [1.0, 0.1])
                    )
                );
                interventions = [iso],
                attributes = clinical_presentation(incubation_period = Gamma(2.0, 1.5))
            )
            @test_throws ArgumentError EpiBranch.analytic_offspring_effect(
                iso, offspring, scheduled_spec
            )
            @test_throws ArgumentError extinction_probability(scheduled_spec)
        end

        @testset "Perfect, unending isolation reduces to F_g(T) alone" begin
            # ε = 0 and D = Inf: every secondary case due before isolation
            # happens, none after.
            α, β, θ, d0 = 3.0, 1.2, 4.0, 1.0
            offspring = Poisson(3.0)
            gt = Exponential(θ)
            incubation = Gamma(α, β)
            iso = Isolation(delay = d0, duration = Inf)
            spec = ModelSpec(
                BranchingProcess(offspring, gt); interventions = [iso],
                attributes = clinical_presentation(incubation_period = incubation)
            )
            law = EpiBranch.analytic_offspring_effect(iso, offspring, spec)

            keep_mean = direct_keep_mean(α, β, θ, d0, 0.0, Inf)
            @test EpiBranch._law_mean(law) ≈ keep_mean * mean(offspring) atol = 1.0e-8
        end

        @testset "Some cases never isolated: ineligible asymptomatic fraction" begin
            α, β, θ, d0 = 2.0, 1.5, 5.0, 1.0
            offspring = NegBin(2.0, 0.5)
            gt = Exponential(θ)
            incubation = Gamma(α, β)
            iso = Isolation(delay = d0, duration = Inf)
            spec = ModelSpec(
                BranchingProcess(offspring, gt); interventions = [iso],
                attributes = clinical_presentation(
                    incubation_period = incubation, prob_asymptomatic = 0.3
                )
            )
            law = EpiBranch.analytic_offspring_effect(iso, offspring, spec)

            keep_mean = direct_keep_mean(α, β, θ, d0, 0.0, Inf)
            mean_direct = (0.3 + 0.7 * keep_mean) * mean(offspring)
            @test EpiBranch._law_mean(law) ≈ mean_direct atol = 1.0e-8
        end

        @testset "A Dirac delay matches the same fixed value" begin
            # `Dirac` is the idiom for a fixed-but-distribution-typed delay
            # throughout the test suite; its point mass must give the same
            # answer as passing the value directly.
            offspring = NegBin(2.0, 0.5)
            gt = Exponential(5.0)
            incubation = Gamma(2.0, 1.5)
            spec_fixed = ModelSpec(
                BranchingProcess(offspring, gt);
                interventions = [Isolation(delay = 1.5, duration = 7.0)],
                attributes = clinical_presentation(incubation_period = incubation)
            )
            spec_dirac = ModelSpec(
                BranchingProcess(offspring, gt);
                interventions = [
                    Isolation(delay = Dirac(1.5), duration = 7.0),
                ],
                attributes = clinical_presentation(incubation_period = incubation)
            )
            law_fixed = EpiBranch.analytic_offspring_effect(
                spec_fixed.interventions[1], offspring, spec_fixed
            )
            law_dirac = EpiBranch.analytic_offspring_effect(
                spec_dirac.interventions[1], offspring, spec_dirac
            )
            @test EpiBranch._law_mean(law_dirac) ≈ EpiBranch._law_mean(law_fixed) atol = 1.0e-8
            @test EpiBranch._pgf(law_dirac, 0.3) ≈ EpiBranch._pgf(law_fixed, 0.3) atol = 1.0e-8
        end

        @testset "A DiscreteNonParametric delay mixes over its own non-integer support" begin
            # Its support need not be a contiguous integer range, unlike the
            # series `_series_range` sums over for other discrete
            # distributions, so this must go through `_mixture_expectation`
            # directly rather than the generic discrete path.
            offspring = NegBin(2.0, 0.5)
            gt = Exponential(5.0)
            incubation = Gamma(2.0, 1.5)
            delay = DiscreteNonParametric([0.5, 3.2], [0.4, 0.6])
            iso = Isolation(delay = delay, duration = Inf)
            spec = ModelSpec(
                BranchingProcess(offspring, gt); interventions = [iso],
                attributes = clinical_presentation(incubation_period = incubation)
            )
            law = EpiBranch.analytic_offspring_effect(iso, offspring, spec)

            direct_mean = sum(
                p * EpiBranch._law_mean(
                    EpiBranch.analytic_offspring_effect(
                        Isolation(delay = b, duration = Inf),
                        offspring, spec
                    )
                ) for (b, p) in zip(support(delay), probs(delay))
            )
            @test EpiBranch._law_mean(law) ≈ direct_mean atol = 1.0e-8
        end

        @testset "A discrete parametric delay mixes over its own pmf" begin
            # Neither `ContinuousUnivariateDistribution` nor
            # `DiscreteNonParametric`, so this exercises the generic discrete
            # path (`_series_range`) rather than either special case.
            offspring = Poisson(2.5)
            gt = Exponential(4.0)
            incubation = Gamma(2.0, 1.0)
            delay = Poisson(1.0)
            iso = Isolation(delay = delay, duration = Inf)
            spec = ModelSpec(
                BranchingProcess(offspring, gt); interventions = [iso],
                attributes = clinical_presentation(incubation_period = incubation)
            )
            law = EpiBranch.analytic_offspring_effect(iso, offspring, spec)

            direct_mean = sum(
                pdf(delay, b) *
                    EpiBranch._law_mean(
                    EpiBranch.analytic_offspring_effect(
                        Isolation(delay = float(b), duration = Inf),
                        offspring, spec
                    )
                ) for b in 0:30
            )
            @test EpiBranch._law_mean(law) ≈ direct_mean atol = 1.0e-6
        end

        @testset "Agrees with simulated secondary-case counts" begin
            # R clearly subcritical once isolated, so a chain almost never
            # reaches `max_cases`: a case near that cap would be cut off
            # before its own secondary cases are drawn, understating the
            # simulated mean for reasons that have nothing to do with
            # isolation's effect.
            offspring = NegBin(1.3, 0.6)
            gt = Exponential(5.0)
            incubation = LogNormal(1.4, 0.4)
            iso = Isolation(delay = Exponential(1.5), duration = Inf)
            spec = ModelSpec(
                BranchingProcess(offspring, gt); interventions = [iso],
                attributes = clinical_presentation(incubation_period = incubation)
            )
            law = EpiBranch.analytic_offspring_effect(iso, offspring, spec)

            # `secondary_case_ids` lists every contact a branching-process case
            # makes, infected or not; only the infected ones are secondary
            # cases in the sense the offspring law counts.
            rng = StableRNG(4)
            counts = Int[]
            for _ in 1:4000
                state = simulate(spec; max_cases = 200, rng)
                for ind in individuals(state)
                    is_infected(ind) || continue
                    push!(
                        counts,
                        count(id -> is_infected(individuals(state)[id]), ind.secondary_case_ids)
                    )
                end
            end
            @test mean(counts) ≈ EpiBranch._law_mean(law) atol = 0.05
        end

        @testset "Refuses what has no closed form here" begin
            offspring = NegBin(2.0, 0.5)
            gt = Exponential(5.0)
            bp = BranchingProcess(offspring, gt)
            clinical = clinical_presentation(incubation_period = LogNormal(1.5, 0.3))

            # No incubation period at all.
            iso = Isolation(delay = 1.0, duration = Inf)
            @test_throws r"needs the incubation period" extinction_probability(
                ModelSpec(bp; interventions = [iso])
            )

            # A custom eligibility rule.
            struct _AgeOnly <: EpiBranch.IsolationEligibility end
            iso_custom = Isolation(
                delay = 1.0, duration = Inf,
                eligibility = _AgeOnly()
            )
            @test_throws r"only covers SymptomaticOnly and AllCases" extinction_probability(
                ModelSpec(bp; interventions = [iso_custom], attributes = clinical)
            )

            # A random duration.
            iso_duration = Isolation(delay = 1.0, duration = Exponential(7.0))
            @test_throws r"needs a fixed `duration`" extinction_probability(
                ModelSpec(bp; interventions = [iso_duration], attributes = clinical)
            )

            # A test sensitivity that depends on the individual.
            iso_fn = Isolation(
                delay = 1.0, duration = Inf,
                test_sensitivity = (rng, ind) -> 0.5
            )
            @test_throws r"not a function of the individual" extinction_probability(
                ModelSpec(bp; interventions = [iso_fn], attributes = clinical)
            )
        end

        @testset "Other analytical functions refuse a GeneratingFunctionOffspring law" begin
            # Isolation's closed form returns a `GeneratingFunctionOffspring`,
            # which `extinction_probability`, `probability_contain` and
            # `reproduction_number` read through its pgf and mean alone, but
            # the superspreading-ranking functions and
            # `end_of_outbreak_probability` need a negative binomial's own
            # dispersion or a Poisson's rate, neither of which it has.
            offspring = NegBin(2.0, 0.5)
            gt = Exponential(5.0)
            iso = Isolation(delay = Exponential(1.0), duration = Inf)
            spec = ModelSpec(
                BranchingProcess(offspring, gt); interventions = [iso],
                attributes = clinical_presentation(incubation_period = LogNormal(1.5, 0.3))
            )

            @test reproduction_number(spec) isa Real
            @test extinction_probability(spec) isa Real
            @test probability_contain(spec) isa Real

            @test_throws ArgumentError proportion_transmission(spec)
            @test_throws ArgumentError proportion_cases_individual(spec)
            @test_throws ArgumentError proportion_cases_offspring(spec)
            @test_throws ArgumentError proportion_cluster_size(spec)
            @test_throws ArgumentError end_of_outbreak_probability(spec, 5.0)
        end
    end

    @testset "Network R" begin
        @testset "Homogeneous contacts" begin
            result = heterogeneous_contact_R(10.0, 0.0, 1.0, 0.1)
            @test result.R ≈ 1.0
            @test result.R_net ≈ 1.0  # no variance → no adjustment
        end

        @testset "Heterogeneous contacts amplify R" begin
            result = heterogeneous_contact_R(10.0, 20.0, 1.0, 0.1)
            @test result.R_net > result.R
        end

        @testset "Zero contacts" begin
            result = heterogeneous_contact_R(0.0, 0.0, 1.0, 0.5)
            @test result.R == 0.0
            @test result.R_net == 0.0
        end
    end

    @testset "Offspring likelihood" begin
        @testset "Basic evaluation" begin
            ll = loglikelihood(OffspringCounts([0, 1, 2, 0, 3]), Poisson(1.2))
            @test isfinite(ll)
            @test ll < 0.0
        end

        @testset "Per-case covariate distributions" begin
            counts = [0, 1, 4, 0, 2]
            μ = [0.5, 0.8, 3.0, 0.5, 1.2]
            dists = NegBin.(μ, 0.5)
            ll = loglikelihood(OffspringCounts(counts), dists)
            @test ll ≈ sum(logpdf(d, x) for (d, x) in zip(dists, counts))
            # Same as evaluating each count against its own distribution one at
            # a time, matching the workaround the vectorised method replaces.
            @test ll ≈
                sum(loglikelihood(OffspringCounts([x]), d) for (d, x) in zip(dists, counts))

            @test_throws ArgumentError loglikelihood(
                OffspringCounts(counts), dists[1:(end - 1)]
            )
        end

        @testset "Zero-truncated variant composes via Distributions.truncated" begin
            counts = [1, 4, 2, 1, 3]
            μ = [0.8, 3.0, 1.2, 0.8, 2.0]
            dists = truncated.(NegBin.(μ, 0.5), 1, Inf)
            ll = loglikelihood(OffspringCounts(counts), dists)
            @test ll ≈ sum(logpdf(d, x) for (d, x) in zip(dists, counts))

            # Scalar single-distribution method also composes with truncated.
            ll_scalar = loglikelihood(OffspringCounts(counts), truncated(NegBin(1.0, 0.5), 1, Inf))
            @test isfinite(ll_scalar)
        end

        @testset "Usable from Turing via product_distribution" begin
            counts = [0, 1, 4, 0, 2]
            μ = [0.5, 0.8, 3.0, 0.5, 1.2]
            dists = NegBin.(μ, 0.5)
            d = product_distribution(dists)
            @test logpdf(d, counts) ≈ loglikelihood(OffspringCounts(counts), dists)
        end
    end

    @testset "MassVaccination closed-form offspring effect" begin
        @testset "A campaign complete before the simulation starts thins R" begin
            c, e = 0.8, 0.6
            mv = MassVaccination(
                leaky_efficacy = e, eligibility_time = -100.0, delay_to_immunity = 10.0,
                coverage = c
            )

            nb_spec = ModelSpec(BranchingProcess(NegBin(2.5, 0.5)); interventions = [mv])
            @test extinction_probability(nb_spec) ≈
                extinction_probability(NegBin(2.5 * (1 - c * e), 0.5))
            @test reproduction_number(nb_spec) ≈ 2.5 * (1 - c * e)

            poisson_spec = ModelSpec(BranchingProcess(Poisson(2.0)); interventions = [mv])
            @test extinction_probability(poisson_spec) ≈
                extinction_probability(Poisson(2.0 * (1 - c * e)))
        end

        @testset "A fully effective, fully delivered campaign gives R = 0" begin
            mv = MassVaccination(leaky_efficacy = 1.0, eligibility_time = -100.0, coverage = 1.0)
            poisson_spec = ModelSpec(BranchingProcess(Poisson(2.0)); interventions = [mv])
            @test reproduction_number(poisson_spec) == 0.0
            @test extinction_probability(poisson_spec) == 1.0

            nb_spec = ModelSpec(BranchingProcess(NegBin(2.5, 0.5)); interventions = [mv])
            @test reproduction_number(nb_spec) == 0.0
        end

        @testset "A rollout still under way during the simulation has no closed form" begin
            mv = MassVaccination(leaky_efficacy = 0.6, eligibility_time = 30.0, coverage = 0.8)
            spec = ModelSpec(BranchingProcess(NegBin(2.5, 0.5)); interventions = [mv])
            @test_throws ArgumentError extinction_probability(spec)
        end

        @testset "Waning protection has no closed form" begin
            mv = MassVaccination(
                leaky_efficacy = 0.6, eligibility_time = -100.0, coverage = 0.8,
                leaky_waning = dt -> exp(-dt / 100)
            )
            spec = ModelSpec(BranchingProcess(NegBin(2.5, 0.5)); interventions = [mv])
            @test_throws ArgumentError extinction_probability(spec)
        end

        @testset "A coverage or protection drawn per person enters through its mean" begin
            draws = MassVaccination(
                leaky_efficacy = Beta(3, 2), eligibility_time = -100.0, coverage = Beta(2, 2)
            )
            fixed = MassVaccination(
                leaky_efficacy = 0.6, eligibility_time = -100.0, coverage = 0.5
            )
            for off in (NegBin(2.5, 0.5), Binomial(5, 0.5))
                a = ModelSpec(BranchingProcess(off); interventions = [draws])
                b = ModelSpec(BranchingProcess(off); interventions = [fixed])
                @test extinction_probability(a) ≈ extinction_probability(b)
                @test reproduction_number(a) ≈ reproduction_number(b)
            end
        end
    end

    @testset "Stacked interventions on a Binomial law fall back to simulation" begin
        mv = MassVaccination(leaky_efficacy = 0.6, eligibility_time = -100.0, coverage = 0.8)
        iso = Isolation(delay = 1.0, duration = Inf)
        spec = ModelSpec(
            BranchingProcess(Binomial(5, 0.3), Gamma(2.0, 2.5));
            attributes = clinical_presentation(incubation_period = LogNormal(1.0, 0.3)),
            interventions = [mv, iso]
        )
        # Neither intervention thins a law given by its generating function.
        # Without a closed form, the likelihood simulates.
        @test !EpiBranch._has_closed_form_law(spec)
        reversed = ModelSpec(
            BranchingProcess(Binomial(5, 0.3), Gamma(2.0, 2.5));
            attributes = clinical_presentation(incubation_period = LogNormal(1.0, 0.3)),
            interventions = [iso, mv]
        )
        @test !EpiBranch._has_closed_form_law(reversed)
        @test_throws ArgumentError reproduction_number(spec)
    end

    @testset "Data wrapper validation" begin
        @test_throws ArgumentError OffspringCounts(Int[])
        @test_throws ArgumentError OffspringCounts([-1, 0, 1])
        @test_throws ArgumentError ChainSizes(Int[])
        @test_throws ArgumentError ChainSizes([0, 1, 2])
        @test_throws ArgumentError ChainLengths(Int[])
        @test_throws ArgumentError ChainLengths([-1, 0])
    end

    @testset "Building data wrappers from contact-tracing records" begin
        @testset "OffspringCounts from infector-infectee pairs" begin
            # 1 infects 2; 2 infects 3 and 4; 3 and 4 are leaves.
            data = OffspringCounts([1, 2, 2], [2, 3, 4])
            @test sort(data.data) == [0, 0, 1, 2]

            # Unlinked cases are recorded with zero offspring.
            data = OffspringCounts([1, 2, 2], [2, 3, 4]; unlinked = 2)
            @test sort(data.data) == [0, 0, 0, 0, 1, 2]

            @test_throws ArgumentError OffspringCounts([1, 2], [1, 3])  # self-loop
            @test_throws ArgumentError OffspringCounts([1, 1], [2, 2])  # duplicated pair
            @test_throws ArgumentError OffspringCounts([1, 3], [2, 2])  # two infectors for case 2
            @test_throws ArgumentError OffspringCounts([1, 2], [2, 1])  # mutual cycle
            @test_throws ArgumentError OffspringCounts([1, 2, 3], [2, 3, 1])  # three-case cycle
            @test_throws ArgumentError OffspringCounts([1, 1], [2, 3, 4])  # length mismatch
            @test_throws ArgumentError OffspringCounts([1], [2]; unlinked = -1)
        end

        @testset "ChainSizes from cluster membership" begin
            # Chain 1 has 2 cases, chain 2 has 1, chain 3 has 3.
            data = ChainSizes(; membership = [1, 1, 2, 3, 3, 3])
            @test sort(data.data) == [1, 2, 3]

            # Singletons are recorded as extra chains of size 1.
            data = ChainSizes(; membership = [1, 1, 2, 3, 3, 3], singletons = 2)
            @test sort(data.data) == [1, 1, 1, 2, 3]

            @test_throws ArgumentError ChainSizes(; membership = [1, 1, 2], singletons = -1)
        end
    end
end

@testset "Closed forms refuse a reshaped offspring law" begin
    off, gt = NegBin(0.8, 0.5), Gamma(2.0, 2.0)
    plain = BranchingProcess(off, gt)
    finite = BranchingProcess(off, gt; population_size = 20)
    windowed = BranchingProcess(Infectiousness(off; until = (:recovered,), kernel = gt))
    susceptible = ModelSpec(plain; attributes = transmission_traits(susceptibility = 0.5))

    @test 0.0 < end_of_outbreak_probability(plain, 5.0) < 1.0
    @test 0.0 < probability_contain(plain) <= 1.0
    @test 0.0 < extinction_probability(plain) <= 1.0
    @test 0.0 < proportion_transmission(plain) < 1.0
    @test reproduction_number(plain) ≈ 0.8

    for reshaped in (finite, windowed, susceptible)
        @test_throws ArgumentError reproduction_number(reshaped)
        @test_throws ArgumentError end_of_outbreak_probability(reshaped, 5.0)
        @test_throws ArgumentError probability_contain(reshaped)
        @test_throws ArgumentError extinction_probability(reshaped)
        @test_throws ArgumentError proportion_transmission(reshaped)
        @test_throws ArgumentError proportion_cases_individual(reshaped)
        @test_throws ArgumentError proportion_cases_offspring(reshaped)
        @test_throws ArgumentError proportion_cluster_size(reshaped)
    end
    @test_throws ArgumentError end_of_outbreak_probability(ModelSpec(finite), 5.0)
    @test_throws "Simulate instead" end_of_outbreak_probability(finite, 5.0)
end

@testset "Isolation analytic effect with a distributed post_isolation_transmission" begin
    offspring = NegBin(2.0, 0.5)
    spec_for(iso) = ModelSpec(
        BranchingProcess(offspring, Exponential(5.0)); interventions = [iso],
        attributes = clinical_presentation(incubation_period = Gamma(2.0, 1.5))
    )
    law(ε) = begin
        iso = Isolation(delay = 1.5, duration = 7.0, post_isolation_transmission = ε)
        EpiBranch.analytic_offspring_effect(iso, offspring, spec_for(iso))
    end
    mixed = law(DiscreteNonParametric([0.1, 0.5], [0.5, 0.5]))
    low, high = law(0.1), law(0.5)
    @test EpiBranch._law_mean(mixed) ≈ (EpiBranch._law_mean(low) + EpiBranch._law_mean(high)) / 2
    for s in (0.0, 0.3, 0.8)
        @test EpiBranch._pgf(mixed, s) ≈ (EpiBranch._pgf(low, s) + EpiBranch._pgf(high, s)) / 2
    end
    @test_throws ArgumentError law((rng, ind) -> 0.2)
end
