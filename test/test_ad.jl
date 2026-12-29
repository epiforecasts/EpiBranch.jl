using Test
using EpiBranch
using Distributions
using Random
using ADTypes
import Enzyme
using DifferentiationInterface
import DifferentiationInterfaceTest as DIT
using FiniteDifferences
using ForwardDiff
import Mooncake
using StableRNGs

# AD correctness tests for the analytical chain-size, chain-length, and
# offspring-count log-likelihoods. Uses `DifferentiationInterfaceTest`
# (DIT) to compare each backend's gradient against a finite-difference
# reference (`res1`) computed up-front with FiniteDifferences.jl.
#
# Scope: ForwardDiff through DIT, plus a Mooncake reverse-mode pass in a
# separate testset below. Enzyme reverse mode is covered for
# `incidence_moments` and for the closed-form `ModelSpec` likelihood. Mooncake is
# the reverse-mode backend the package targets, so the analytical likelihoods are checked both ways. It is not run
# through DIT because DIT's correctness harness builds its reverse rule
# through the `ChainSizes`/etc. data constructor (including its validation
# branch) and errors there; a direct gradient comparison against ForwardDiff
# avoids that while still exercising the reverse path over the likelihood.
# ReverseDiff is left out — no rule for the `logabsgamma` in the NegBin
# chain-size path. The per-backend-tag scenario pattern from
# CensoredDistributions.jl is the remaining end state; see #105. The
# model-route testset below covers Enzyme as well as Mooncake.

@testset "AD" begin
    sizes_data = [1, 2, 1, 3, 1, 5, 2]
    lengths_data = [0, 1, 2, 0, 3, 1]
    counts_data = [0, 1, 2, 0, 3, 1, 0]
    incidence_steps = 7

    fdm = central_fdm(5, 1)
    fd_grad(f, x) = first(FiniteDifferences.grad(fdm, f, x))

    # Each scenario pairs a function-of-parameters with its starting
    # point. `Constant`-wrapped data is passed positionally so DIT
    # differentiates only through the model parameters. `res1` is the
    # reference gradient that DIT compares each backend against.
    function scenario(f, x, data)
        g = fd_grad(p -> f(p, data), x)
        return DIT.Scenario{:gradient, :out}(f, x, Constant(data); res1 = g)
    end

    scenarios = [
        scenario((R, d) -> loglikelihood(ChainSizes(d), Poisson(R[1])), [0.5], sizes_data),
        scenario(
            (θ, d) -> loglikelihood(ChainSizes(d), NegBin(θ[1], θ[2])),
            [0.5, 0.5], sizes_data
        ),
        scenario(
            (R, d) -> loglikelihood(ChainLengths(d), Poisson(R[1])),
            [0.5], lengths_data
        ),
        scenario(
            (R, d) -> loglikelihood(OffspringCounts(d), Poisson(R[1])),
            [0.5], counts_data
        ),
        # A `Reporting` step thins the chain-size law through
        # `ThinnedChainSize`, whose cached normalising constant must hold
        # a `Dual` for this to differentiate.
        scenario(
            (R, d) -> loglikelihood(
                ChainSizes(d),
                ModelSpec(
                    BranchingProcess(Poisson(R[1]));
                    progression = [Reporting(delay = Dirac(0.0), probability = 0.7, from = :infection)]
                )
            ),
            [0.5], sizes_data
        ),
        # Whole-chain detection reweights the chain-size law through
        # `DetectedChainSize`, whose cached normalising constant must also
        # hold a `Dual` for this to differentiate.
        scenario(
            (R, d) -> loglikelihood(
                ChainSizes(d),
                ModelSpec(
                    BranchingProcess(Poisson(R[1]));
                    observation = ChainDetection(0.4)
                )
            ),
            [0.5], sizes_data
        ),
        # Nested automatic differentiation: `incidence_moments` itself calls
        # ForwardDiff on the calendar-time PGF, so this differentiates
        # ForwardDiff through ForwardDiff.
        scenario(
            (R, n) -> sum(incidence_moments(NegBin(R[1], 0.5), LogNormal(1.6, 0.5), n).cov),
            [1.2], incidence_steps
        ),
        # The reporting probability enters the same PGF, so it differentiates
        # alongside the offspring parameter.
        scenario(
            (θ, n) -> sum(
                incidence_moments(
                    NegBin(θ[1], 0.5), LogNormal(1.6, 0.5), n;
                    reporting_probability = θ[2], reporting_delay = Gamma(2.0, 1.0)
                ).cov
            ),
            [1.2, 0.6], incidence_steps
        ),
        # A multi-type process differentiates through its offspring matrix.
        scenario(
            (θ, n) -> sum(
                incidence_moments(
                    EpiBranch.MultiTypeOffspring([θ[1] 0.4; 0.3 θ[2]], R -> NegBin(R, 0.5)),
                    LogNormal(1.6, 0.5), n; n_initial = [0, 1]
                ).cov
            ),
            [1.2, 0.9], incidence_steps
        ),
    ]

    DIT.test_differentiation(
        [AutoForwardDiff()], scenarios;
        correctness = true,
        type_stability = :none,
        logging = false,
        rtol = 1.0e-5,
        atol = 1.0e-8
    )
end

@testset "logsumexp differentiates through a generator" begin
    f_gen(x) = EpiBranch.logsumexp(xi * x for xi in (1.0, 2.0))
    f_vec(x) = EpiBranch.logsumexp([x, 2x])
    @test ForwardDiff.derivative(f_gen, 1.0) ≈ ForwardDiff.derivative(f_vec, 1.0)
end

# Reverse-mode compilation is slow. The Mooncake and Enzyme checks do not
# depend on the Julia version, so they run once, on the newest version in CI.
# The ForwardDiff checks run on every version.
if VERSION >= v"1.11"
    # Reverse-mode (Mooncake) coverage of the same analytical likelihoods. Each
    # gradient is taken with respect to the distribution parameters and must match
    # the ForwardDiff gradient. This exercises the reverse path end to end without
    # the DIT harness that trips over the data constructor.
    @testset "AD (Mooncake reverse mode)" begin
        sizes_data = [1, 2, 1, 3, 1, 5, 2]
        lengths_data = [0, 1, 2, 0, 3, 1]
        counts_data = [0, 1, 2, 0, 3, 1, 0]
        mooncake = AutoMooncake(; config = nothing)

        cases = [
            (R -> loglikelihood(ChainSizes(sizes_data), Poisson(R[1])), [0.5]),
            (θ -> loglikelihood(ChainSizes(sizes_data), NegBin(θ[1], θ[2])), [0.5, 0.5]),
            (R -> loglikelihood(ChainLengths(lengths_data), Poisson(R[1])), [0.5]),
            (R -> loglikelihood(OffspringCounts(counts_data), Poisson(R[1])), [0.5]),
        ]

        for (f, x) in cases
            g_reverse = DifferentiationInterface.gradient(f, mooncake, x)
            g_forward = DifferentiationInterface.gradient(f, AutoForwardDiff(), x)
            @test g_reverse ≈ g_forward rtol = 1.0e-6
        end
    end

    # Reverse mode through the model constructors and likelihood wrappers, each
    # checked against ForwardDiff.
    @testset "AD (reverse mode through the model route)" begin
        sizes_data = [1, 2, 1, 3, 1, 5, 2]
        lengths_data = [0, 1, 2, 0, 3, 1]
        many_sizes = [1, 1, 2, 1, 3, 1, 1, 5, 2, 1, 1, 4, 1, 2, 1, 1, 7, 1, 2, 1]
        summed(law) = sum(y -> logpdf(law, y), many_sizes)

        mooncake = AutoMooncake(; config = nothing)
        enzyme = AutoEnzyme(; mode = Enzyme.Reverse)
        enzyme_activity = AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse))

        function check(f, x, backends)
            g_forward = DifferentiationInterface.gradient(f, AutoForwardDiff(), x)
            for backend in backends
                g = DifferentiationInterface.gradient(f, backend, x)
                @test g ≈ g_forward rtol = 1.0e-6
            end
            return g_forward
        end

        bare_model = [
            (R -> (BranchingProcess(Poisson(R[1])); R[1]^2), [0.5]),
            (R -> loglikelihood(ChainSizes(sizes_data), BranchingProcess(Poisson(R[1]))), [0.5]),
            (
                θ -> loglikelihood(ChainSizes(sizes_data), BranchingProcess(NegBin(θ[1], θ[2]))),
                [0.5, 0.5],
            ),
            (
                R -> loglikelihood(ChainLengths(lengths_data), BranchingProcess(Poisson(R[1]))),
                [0.5],
            ),
            (R -> summed(chain_size_distribution(BranchingProcess(Poisson(R[1])))), [0.4]),
            (R -> logpdf(offspring_distribution(BranchingProcess(Poisson(R[1]))), 2), [0.5]),
            (R -> logpdf(chain_length_distribution(BranchingProcess(Poisson(R[1]))), 2), [0.5]),
        ]
        for (f, x) in bare_model
            check(f, x, (mooncake, enzyme))
        end
        @test only(
            check(
                R -> summed(chain_size_distribution(BranchingProcess(Poisson(R[1])))),
                [0.4], (mooncake, enzyme)
            )
        ) ≈ 8.5

        clinical = clinical_presentation(
            incubation_period = LogNormal(1.5, 0.5), prob_asymptomatic = 0.0
        )
        iso = Isolation(delay = Exponential(1.0), duration = Inf)
        with_intervention(R) = ModelSpec(
            BranchingProcess(Poisson(R[1])); interventions = [iso], attributes = clinical
        )
        intervention_cases = [
            R -> (with_intervention(R); R[1]^2),
            R -> (chain_size_distribution(with_intervention(R)); R[1]^2),
            R -> (chain_length_distribution(with_intervention(R)); R[1]^2),
        ]
        for f in intervention_cases
            check(f, [0.5], (mooncake,))
        end
        check(intervention_cases[1], [0.5], (enzyme,))
        check(intervention_cases[3], [0.5], (enzyme,))

        spec_cases = [
            R -> loglikelihood(
                ChainSizes(sizes_data),
                ModelSpec(
                    BranchingProcess(Poisson(R[1]));
                    progression = [Reporting(delay = Dirac(0.0), probability = 0.7, from = :infection)]
                )
            ),
            R -> loglikelihood(
                ChainSizes(sizes_data),
                ModelSpec(BranchingProcess(Poisson(R[1])); observation = ChainDetection(0.4))
            ),
            R -> logpdf(offspring_distribution(ModelSpec(BranchingProcess(Poisson(R[1])))), 2),
        ]
        for f in spec_cases
            check(f, [0.5], (mooncake,))
        end
        check(spec_cases[3], [0.5], (enzyme,))

        # Enzyme refuses a chain-length likelihood estimated by simulation and gives
        # the extension's message instead of a compilation error from the simulator.
        # The chain-size version has its own rule, in the EnzymeCore extension.
        simulated(R) = loglikelihood(
            ChainLengths(lengths_data),
            ModelSpec(BranchingProcess(Poisson(R[1])); interventions = [iso], attributes = clinical);
            n_runs = 20, rng = StableRNG(1)
        )
        @test_throws "estimated by simulation" DifferentiationInterface.gradient(
            simulated, enzyme_activity, [0.5]
        )
    end

    @testset "AD (Enzyme reverse mode) through a Reporting spec" begin
        sizes_data = [1, 2, 1, 3, 1, 5, 2]
        f(R) = loglikelihood(
            ChainSizes(sizes_data),
            ModelSpec(
                BranchingProcess(Poisson(R[1]));
                progression = [Reporting(delay = Dirac(0.0), probability = 0.7, from = :infection)]
            )
        )
        x = [0.5]
        g_reverse = DifferentiationInterface.gradient(f, AutoEnzyme(; mode = Enzyme.Reverse), x)
        g_forward = DifferentiationInterface.gradient(f, AutoForwardDiff(), x)
        @test g_reverse ≈ g_forward rtol = 1.0e-6

        f_sim(R) = loglikelihood(
            ChainSizes(sizes_data),
            ModelSpec(
                BranchingProcess(Poisson(R[1]));
                progression = [Reporting(delay = Dirac(0.0), probability = ind -> 0.7, from = :infection)]
            );
            n_runs = 10
        )
        # Enzyme refuses it, with its own activity error before the clear one
        # now that the closed-form check no longer reads the process.
        @test_throws Exception DifferentiationInterface.gradient(
            f_sim, AutoEnzyme(; mode = Enzyme.Reverse), x
        )
    end

    @testset "AD (reverse mode) through incidence_moments" begin
        y = [6, 7, 8, 9, 10, 11]
        function moment_loglik(x)
            m = incidence_moments(
                NegBin(x[1], x[2]), Gamma(x[3], x[4]), length(y); n_initial = 5,
                reporting_probability = x[5], reporting_delay = Gamma(x[6], 1.0)
            )
            return logpdf(MvNormal(m.mean, Matrix(m.cov)), y)
        end
        x0 = [1.2, 0.5, 2.0, 2.0, 0.7, 2.0]
        g_forward = DifferentiationInterface.gradient(moment_loglik, AutoForwardDiff(), x0)
        backends = [AutoMooncake(; config = nothing), AutoEnzyme(; mode = Enzyme.Reverse)]
        for backend in backends
            g = DifferentiationInterface.gradient(moment_loglik, backend, x0)
            @test g ≈ g_forward rtol = 1.0e-6
        end
    end

    # A likelihood estimated by simulation has no useful gradient. Mooncake refuses
    # it with a clear error instead of failing inside the simulator.
    @testset "AD (Mooncake) refuses a simulation-estimated likelihood" begin
        # Contact tracing has no closed form; the likelihood simulates.
        iso = Isolation(delay = 1.0, duration = 10.0)
        tracing = ContactTracing(probability = 0.5, delay = 1.0, action = Quarantine(duration = Inf))
        clinical = clinical_presentation(incubation_period = LogNormal(1.0, 0.3))
        data = ChainSizes([1, 2, 1, 3, 1, 5, 2, 50])
        function simulated_loglik(x)
            model = ModelSpec(
                BranchingProcess(Poisson(x[1]), Exponential(5.0));
                interventions = [iso, tracing], attributes = clinical
            )
            return loglikelihood(data, model; max_cases = 50, n_runs = 20, rng = StableRNG(1))
        end
        @test isfinite(simulated_loglik([0.8]))
        err = try
            DifferentiationInterface.gradient(simulated_loglik, AutoMooncake(; config = nothing), [0.8])
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("cannot differentiate a simulation", err.msg)
    end

    @testset "AD (Mooncake forward mode) through a process" begin
        mooncake = AutoMooncakeForward(; config = nothing)
        process(R) = BranchingProcess(Poisson(R), Gamma(2.0, 1.0))
        for data in (ChainSizes([1, 2, 1, 3]), ChainLengths([0, 1, 2, 0]))
            f = R -> loglikelihood(data, process(R[1]))
            g = DifferentiationInterface.gradient(f, mooncake, [0.6])
            @test g ≈ ForwardDiff.gradient(f, [0.6])
        end

        # Reading the campaigns of a count-level model.
        campaign = ModelSpec(
            BranchingProcess(Poisson(1.5), Dirac(1); population_size = 1000);
            interventions = [
                CapacityConstrained(
                    MassVaccination(leaky_efficacy = 0.5, coverage = 0.5, eligibility_time = 0.0);
                    budget_per_period = 10, period = 1.0
                ),
            ]
        )
        n_campaigns(x) = x[1] * length(EpiBranch.count_rule(campaign).campaigns)
        @test DifferentiationInterface.gradient(n_campaigns, mooncake, [2.0]) ≈ [1.0]
    end

    @testset "AD (Mooncake) refuses simulations it cannot differentiate" begin
        forward = AutoMooncakeForward(; config = nothing)
        rev = AutoMooncake(; config = nothing)

        # A run that follows each person reads task-local storage, which crashes
        # forward mode.
        people(x) = x[1] * simulate(
            BranchingProcess(Poisson(x[1]), Gamma(2.0, 2.5)); n_initial = 5, max_time = 5
        ).cumulative_cases
        @test_throws ArgumentError DifferentiationInterface.gradient(people, forward, [0.6])
        saved = simulate(
            BranchingProcess(Poisson(0.6), Gamma(2.0, 2.5)); n_initial = 5, max_time = 5,
            rng = StableRNG(1)
        )
        continued(x) = x[1] * simulate(
            BranchingProcess(Poisson(0.6), Gamma(2.0, 2.5)), copy(saved); max_time = 10
        ).cumulative_cases
        @test_throws ArgumentError DifferentiationInterface.gradient(continued, forward, [0.6])

        # Counts are drawn as integers, so a parameter of the model has no gradient.
        function cases(R)
            model = BranchingProcess(Poisson(R), Dirac(1); population_size = 1000)
            return Float64(
                simulate(
                    model; n_initial = 5, max_time = 5, max_generations = nothing,
                    rng = StableRNG(1)
                ).cumulative_cases
            )
        end
        @test_throws ArgumentError DifferentiationInterface.gradient(x -> cases(x[1]), forward, [1.5])
        @test isnan(only(DifferentiationInterface.gradient(x -> cases(x[1]), rev, [1.5])))

        # A parameter outside the simulated model keeps its gradient.
        function scaled(x)
            model = BranchingProcess(Poisson(1.5), Dirac(1); population_size = 1000)
            n = Float64(
                simulate(
                    model; n_initial = 5, max_time = 5, max_generations = nothing,
                    rng = StableRNG(1)
                ).cumulative_cases
            )
            return logpdf(Poisson(x[1] * n), 10)
        end
        n = cases(1.5)
        expected = [10 / 2.0 - n]
        for backend in (forward, rev)
            @test DifferentiationInterface.gradient(scaled, backend, [2.0]) ≈ expected
        end
    end

    @testset "AD (Mooncake) count-level refusal helpers" begin
        ext = Base.get_extension(EpiBranch, :EpiBranchMooncakeExt)
        D = ext.Dual
        @test_throws ArgumentError ext.Mooncake.frule!!(D(EpiBranch._take_pooled!, nothing), D(nothing, nothing))
        @test_throws ArgumentError ext.Mooncake.frule!!(D(EpiBranch._return_pooled!, nothing), D(nothing, nothing))
        Tg = ext.Mooncake.Tangent
        @test !ext._nonzero(0.0)
        @test ext._nonzero(0.5)
        @test !ext._nonzero((0.0, [0.0, 0.0]))
        @test ext._nonzero((a = 0.0, b = [0.0, 1.0]))
        @test ext._nonzero(Tg((a = 0.0, b = (0.0, 2.0))))
        @test !ext._nonzero(:symbol)
        @test isnan(ext._poison(1.0))
        @test all(isnan, ext._poison((1.0, 2.0)))
        @test ext._poison(Tg((a = 1.0,))).fields.a |> isnan
        @test ext._poison(:symbol) === :symbol
        v = [1.0, 2.0]
        @test ext._poison(v) === v && all(isnan, v)
        vt = [Tg((a = 1.0,)), Tg((a = 2.0,))]
        @test all(x -> isnan(x.fields.a), ext._poison(vt))
        mt = ext.Mooncake.MutableTangent((a = 1.0, b = [3.0]))
        @test ext._poison(mt) === mt
        @test isnan(mt.fields.a) && all(isnan, mt.fields.b)
    end

    @testset "AD (Mooncake) through the closed form of Isolation" begin
        mooncake = AutoMooncake(; config = nothing)
        isolated(R, delay) = ModelSpec(
            BranchingProcess(Poisson(R), Gamma(2.0, 2.5));
            attributes = clinical_presentation(incubation_period = 3.0, prob_asymptomatic = 0.2),
            interventions = [Isolation(delay = delay, duration = Inf)]
        )
        for (f, x) in (
                (θ -> loglikelihood(ChainSizes([1, 2, 1, 3]), isolated(θ[1], 1.0)), [0.6]),
                (θ -> reproduction_number(isolated(θ[1], θ[2])), [0.6, 1.0]),
            )
            g = DifferentiationInterface.gradient(f, mooncake, x)
            @test g ≈ ForwardDiff.gradient(f, x)
            @test all(!iszero, g)
        end
    end

    # The model is built inside the differentiated function, as in a Turing model.
    # The `ModelSpec` constructor and the closed-form chain-size path both run
    # under Mooncake, with and without a `Reporting` step.
    @testset "AD (Mooncake) through a ModelSpec built in the function" begin
        sizes_data = [1, 2, 1, 3, 1, 5, 2]
        mooncake = AutoMooncake(; config = nothing)
        spec(R) = ModelSpec(BranchingProcess(Poisson(R), Exponential(1.0)))
        reported(R, ρ) = ModelSpec(
            BranchingProcess(Poisson(R), Exponential(1.0));
            progression = [Reporting(; delay = Exponential(1.0), probability = ρ, from = :infection)]
        )

        cases = [
            (R -> loglikelihood(ChainSizes(sizes_data), spec(R[1])), [0.5]),
            (θ -> loglikelihood(ChainSizes(sizes_data), reported(θ[1], θ[2])), [0.5, 0.7]),
        ]
        for (f, x) in cases
            g_reverse = DifferentiationInterface.gradient(f, mooncake, x)
            g_forward = DifferentiationInterface.gradient(f, AutoForwardDiff(), x)
            @test all(isfinite, g_reverse)
            @test g_reverse ≈ g_forward rtol = 1.0e-6
        end
        @test loglikelihood(ChainSizes(sizes_data), spec(0.5)) ≈
            loglikelihood(ChainSizes(sizes_data), Poisson(0.5))
    end
end

# A gradient of an outbreak summary through the forward simulator, w.r.t. a
# generation-time parameter — the capability the eltype-generic state opens up.
# The tree is held fixed (same seed, offspring independent of the timing
# parameter), so only the times vary with μ. For LogNormal(μ, σ) contact
# intervals each interval's ∂/∂μ equals the interval itself, so the derivative
# of the total infection time equals that total — a check with a known answer.
@testset "AD through the forward simulator (timing gradient)" begin
    function total_infection_time(μ)
        model = BranchingProcess(NegBin(3.0, 0.5), LogNormal(μ, 0.5))
        state = simulate(
            model; n_initial = 5, rng = StableRNG(20260701),
            stopping_rules = [Extinction(), MaxGenerations(6)]
        )
        return sum(ind.infection_time for ind in individuals(state))
    end

    μ0 = 1.6
    value = total_infection_time(μ0)
    grad = ForwardDiff.derivative(total_infection_time, μ0)

    @test isfinite(grad)
    @test grad > 0
    @test isapprox(grad, value; rtol = 1.0e-8)        # ∂/∂μ equals the total itself
    fd = central_fdm(5, 1)(total_infection_time, μ0)
    @test isapprox(grad, fd; rtol = 1.0e-4)           # finite-difference cross-check

    # The default (non-AD) run is unchanged: the state carries Float64.
    plain = simulate(
        BranchingProcess(NegBin(3.0, 0.5), LogNormal(1.6, 0.5));
        n_initial = 1, rng = StableRNG(1),
        stopping_rules = [Extinction(), MaxGenerations(3)]
    )
    @test EpiBranch._timetype(plain) === Float64
end

# The same capability for the fixed-size Sellke pool: a dual β flows through the
# crossing times, so the derivative of a smooth outbreak summary with respect to
# β falls out by forward mode. The infected set is held fixed here — a small step
# keeps every crossing on the same side of every event — so the total infection
# time is smooth in β with a within-piece derivative a tiny finite difference
# confirms. How the final size itself moves with β is discontinuous and is the
# unbiased estimator's job (StochasticAD), not forward mode.
@testset "AD through the Sellke pool (timing gradient)" begin
    seed = 20260701
    build(β) = ModelSpec(
        HomogeneousProcess(; transmission_rate = β, population_size = 500);
        progression = [
            Transition(
                :recovered; from = :infection,
                delay = Exponential(1.0), terminal = true
            ),
        ]
    )
    function total_infection_time(β)
        state = simulate(build(β); n_initial = 5, rng = StableRNG(seed))
        return sum(
            ind.infection_time
                for ind in individuals(state)
                if get(ind.state, :infected, false)
        )
    end

    β0 = 2.0
    plain = simulate(build(β0); n_initial = 5, rng = StableRNG(seed))
    dual = simulate(build(ForwardDiff.Dual(β0, 1.0)); n_initial = 5, rng = StableRNG(seed))

    # A dual β makes an Individual{Dual} pool; the primal trajectory is unchanged.
    @test EpiBranch._timetype(plain) === Float64
    @test EpiBranch._timetype(dual) <: ForwardDiff.Dual
    @test dual.cumulative_cases == plain.cumulative_cases
    # `isequal`, not `==`, since a never-infected individual's `infection_time`
    # is `NaN` on both sides.
    @test all(
        isequal(ForwardDiff.value(d.infection_time), p.infection_time)
            for (d, p) in zip(individuals(dual), individuals(plain))
    )

    grad = ForwardDiff.derivative(total_infection_time, β0)
    @test isfinite(grad)
    @test grad < 0        # faster spread pulls the same infections earlier

    h = 1.0e-6              # a step small enough to keep the infected set fixed
    fd = (total_infection_time(β0 + h) - total_infection_time(β0 - h)) / (2h)
    @test isapprox(grad, fd; rtol = 1.0e-4)
end

# Interventions act on the timing layer, so a run carrying an `Isolation`
# intervention must still differentiate: the isolation time is `onset + delay`,
# a dual under AD, and `set_isolated!`/`isolation_time` have to carry it rather
# than pin `Float64`.
@testset "AD through the forward simulator (isolation timing)" begin
    clinical = clinical_presentation(
        incubation_period = LogNormal(1.5, 0.5), prob_asymptomatic = 0.0
    )
    iso = Isolation(delay = Exponential(1.0), duration = Inf)
    function total_infection_time(μ)
        model = BranchingProcess(NegBin(2.0, 0.5), LogNormal(μ, 0.5))
        state = simulate(
            ModelSpec(model; interventions = [iso], attributes = clinical);
            n_initial = 20, rng = StableRNG(20260701),
            stopping_rules = [Extinction(), MaxGenerations(5)]
        )
        return sum(ind.infection_time for ind in individuals(state) if is_infected(ind))
    end

    μ0 = 1.6
    @test isfinite(total_infection_time(μ0))
    grad = ForwardDiff.derivative(total_infection_time, μ0)
    @test isfinite(grad)
end

# The `until`-window censor reads the infector's removal time (`:died_time` /
# `:recovered_time`), which is a dual once a timing parameter is differentiated,
# and `WindowCensor.competing_risk` must therefore not assert `::Float64`.
@testset "AD through the forward simulator (until-window censoring)" begin
    history = [
        Transition(:infectious, from = :infection, delay = LogNormal(1.0, 0.3)),
        Transition(:onset, from = :infection, delay = LogNormal(1.6, 0.4)),
        Transition(
            :died, from = :onset, delay = Gamma(2.0, 3.0),
            probability = 0.6, terminal = true
        ),
        Transition(:recovered, from = :onset, delay = Gamma(2.0, 5.0), terminal = true),
    ]
    function total_infection_time(θ)
        community = Infectiousness(
            NegBin(1.5, 0.5);
            from = :infectious, until = (:recovered, :died), kernel = Gamma(2.0, θ)
        )
        state = simulate(
            ModelSpec(BranchingProcess(community); progression = history);
            n_initial = 20, rng = StableRNG(20260701),
            stopping_rules = [Extinction(), MaxGenerations(5)]
        )
        return sum(ind.infection_time for ind in individuals(state) if is_infected(ind))
    end

    θ0 = 2.0
    @test isfinite(total_infection_time(θ0))
    grad = ForwardDiff.derivative(total_infection_time, θ0)
    @test isfinite(grad)
end

# Contact tracing carries dual timing too: FlagOnly writes a dual
# `:_traced_isolation_time` (from onset) that Isolation reads, and depth-2 tracing
# reads the infector's dual `:trace_time`. Exercises the eltype-generic reads in
# isolation.jl and contact_tracing.jl that the isolation-only test above misses.
@testset "AD through the forward simulator (contact tracing + isolation)" begin
    clinical = clinical_presentation(
        incubation_period = LogNormal(1.5, 0.5), prob_asymptomatic = 0.0
    )
    iso = Isolation(delay = Exponential(1.0), duration = Inf)
    ct = ContactTracing(
        probability = 1.0, delay = Exponential(0.5),
        action = FlagOnly(), depth = 2
    )
    function total_infection_time(μ)
        model = BranchingProcess(NegBin(2.0, 0.5), LogNormal(μ, 0.5))
        state = simulate(
            ModelSpec(model; interventions = [iso, ct], attributes = clinical);
            n_initial = 20, rng = StableRNG(20260701),
            stopping_rules = [Extinction(), MaxGenerations(5)]
        )
        return sum(ind.infection_time for ind in individuals(state) if is_infected(ind))
    end

    μ0 = 1.6
    @test isfinite(total_infection_time(μ0))
    grad = ForwardDiff.derivative(total_infection_time, μ0)
    @test isfinite(grad)
end

@testset "AD through tracing whose rule can change, stopped by max_time" begin
    tracing(; kwargs...) = ContactTracing(;
        probability = 0.6, delay = Exponential(0.5), action = Quarantine(duration = Inf), kwargs...
    )
    cases = [
        "previously traced" => tracing(eligibility = OnSymptomOnset() & !PreviouslyTraced()),
        "after a number of infections" => Scheduled(tracing(); start_after = Infections(8)),
        "after a number of reports" => Scheduled(tracing(); start_after = ReportedCases(3)),
        "predicate" => Scheduled(tracing(), state -> state.cumulative_cases >= 8),
    ]
    for (name, intervention) in cases
        function total_infection_time(β)
            model = ModelSpec(
                HomogeneousProcess(transmission_rate = β, population_size = 60);
                attributes = clinical_presentation(incubation_period = 1.0),
                progression = [
                    Transition(:recovered; from = :infection, delay = 5.0, terminal = true),
                    Reporting(probability = 0.8, delay = Exponential(0.3)),
                ],
                interventions = [intervention]
            )
            state = simulate(model; n_initial = 5, max_time = 3.0, rng = StableRNG(7))
            return sum(i.infection_time for i in individuals(state) if is_infected(i))
        end
        @testset "$name" begin
            reference = FiniteDifferences.central_fdm(5, 1; max_range = 1.0e-4)(
                total_infection_time, 1.5
            )
            @test ForwardDiff.derivative(total_infection_time, 1.5) ≈ reference rtol = 1.0e-5
        end
    end
end

# Ring vaccination stores a dual vaccination time (the trace-driven isolation
# time) and reads it back on both the susceptibility and onward-transmission
# sides — the `:vaccination_time` reads that were still pinned to Float64.
@testset "AD through the forward simulator (ring vaccination)" begin
    clinical = clinical_presentation(
        incubation_period = LogNormal(1.5, 0.5), prob_asymptomatic = 0.0
    )
    iso = Isolation(delay = Exponential(1.0), duration = Inf)
    ct = ContactTracing(
        probability = 1.0, delay = Exponential(0.5),
        action = Quarantine(duration = Inf)
    )
    rv = RingVaccination(leaky_efficacy = 0.8, infectiousness_efficacy = 0.5)
    function total_infection_time(μ)
        model = BranchingProcess(NegBin(2.0, 0.5), LogNormal(μ, 0.5))
        state = simulate(
            ModelSpec(model; interventions = [iso, ct, rv], attributes = clinical);
            n_initial = 20, rng = StableRNG(20260701),
            stopping_rules = [Extinction(), MaxGenerations(5)]
        )
        return sum(ind.infection_time for ind in individuals(state) if is_infected(ind))
    end

    μ0 = 1.6
    @test isfinite(total_infection_time(μ0))
    grad = ForwardDiff.derivative(total_infection_time, μ0)
    @test isfinite(grad)
end

# A scalar vaccination parameter stays on the intervention and reaches the
# competing risk with its type intact, so a derivative can be taken with
# respect to it.
@testset "AD through scalar vaccination parameters" begin
    contact = Individual(id = 2, parent_id = 1, infection_time = 10.0)
    contact.state[:vaccinated] = true
    contact.state[:vaccination_time] = 2.0
    contact.state[:vaccine_efficacy] = 0.6
    parent = Individual(id = 1, infection_time = 0.0)
    parent.state[:vaccinated] = true
    parent.state[:vaccination_time] = 2.0
    parent.state[:vaccine_efficacy] = 0.6

    immunity(delay) = EpiBranch._contact_risk(
        RingVaccination(leaky_efficacy = 0.6, delay_to_immunity = delay), contact
    ).event_time
    @test ForwardDiff.derivative(immunity, 3.0) == 1.0

    # The contact-side block composes the stored protection with the
    # post-exposure one, so the derivative is 1 - protection.
    block(post) = EpiBranch._contact_risk(
        RingVaccination(
            leaky_efficacy = 0.6, delay_to_immunity = 3.0,
            post_exposure_efficacy = post
        ), contact
    ).block_probability
    @test ForwardDiff.derivative(block, 0.5) ≈ 0.4

    onward(protection) = EpiBranch._onward_risk(
        RingVaccination(leaky_efficacy = 0.6, infectiousness_efficacy = protection),
        parent, contact
    ).block_probability
    @test ForwardDiff.derivative(onward, 0.5) == 1.0
end

# `dose_delay` reaches the simulation through the schedule validation the
# `ModelSpec` runs, which a derivative has to survive.
@testset "AD through a scalar dose_delay" begin
    clinical = clinical_presentation(
        incubation_period = LogNormal(1.5, 0.5), prob_asymptomatic = 0.0
    )
    iso = Isolation(delay = Exponential(1.0), duration = Inf)
    ct = ContactTracing(
        probability = 1.0, delay = Exponential(0.5),
        action = Quarantine(duration = Inf)
    )
    process = BranchingProcess(Poisson(2.0), Exponential(5.0))
    run_with(interventions) = simulate(
        ModelSpec(process; interventions = interventions, attributes = clinical);
        condition = 50:200, max_cases = 200, rng = StableRNG(31)
    )
    dosed(state, flag = :vaccinated_boost) = filter(
        ind -> get(ind.state, flag, false), individuals(state)
    )

    # A dose with no prerequisite reaches the schedule validation by a different
    # path from a boost, so cover it on its own as well.
    single(delay) = sum(
        ind.state[:vaccination_time]
            for ind in dosed(
                run_with([iso, ct, RingVaccination(leaky_efficacy = 0.5, dose_delay = delay)]),
                :vaccinated
            )
    )
    n_single = length(
        dosed(
            run_with([iso, ct, RingVaccination(leaky_efficacy = 0.5, dose_delay = 7.0)]),
            :vaccinated
        )
    )
    @test n_single > 0  # otherwise the test is vacuous
    @test ForwardDiff.derivative(single, 7.0) == n_single

    # Each boost lands `dose_delay` days after its trace, so the derivative of
    # the boosts' total timing is the number of boosts given.
    prime = RingVaccination(leaky_efficacy = 0.6, dose_label = :prime)
    boost(delay) = RingVaccination(
        leaky_efficacy = 0.5, dose_delay = delay,
        requires_dose = :prime, dose_label = :boost
    )
    boost_time(delay) = sum(
        ind.state[:vaccination_time_boost]
            for ind in dosed(run_with([iso, ct, prime, boost(delay)]))
    )
    n_boosted = length(dosed(run_with([iso, ct, prime, boost(28.0)])))
    @test n_boosted > 0  # otherwise the test is vacuous
    @test ForwardDiff.derivative(boost_time, 28.0) == n_boosted
end

# Efficacy and delay to immunity propagate as duals through every vaccination
# type into the state each dose records. The recorded immunity time moves one
# for one with the delay, so its derivative is the number of doses given.
@testset "AD through vaccination protection and delay to immunity" begin
    clinical = clinical_presentation(
        incubation_period = LogNormal(1.5, 0.5), prob_asymptomatic = 0.0
    )
    iso = Isolation(
        delay = Exponential(1.0),
        post_isolation_transmission = 0.3, duration = Inf
    )
    ct = ContactTracing(
        probability = 1.0, delay = Exponential(0.5),
        action = Quarantine(duration = Inf)
    )
    function recorded_effect(make_vaccination, key)
        return function (x)
            spec = ModelSpec(
                BranchingProcess(NegBin(2.0, 0.5), LogNormal(1.6, 0.5));
                interventions = [iso, ct, make_vaccination(x)],
                attributes = [clinical, groups(4)]
            )
            state = simulate(
                spec; n_initial = 20, rng = StableRNG(20260701),
                stopping_rules = [Extinction(), MaxGenerations(5)]
            )
            read(ind) = key === :vaccine_efficacy ? vaccine_efficacy(ind) : ind.state[key]
            doses = [read(ind) for ind in individuals(state) if is_vaccinated(ind)]
            return (sum(doses), length(doses))
        end
    end
    delays = (
        x -> RingVaccination(leaky_efficacy = 0.8, delay_to_immunity = x),
        x -> MassVaccination(leaky_efficacy = 0.8, eligibility_time = 2.0, delay_to_immunity = x),
        x -> GroupVaccination(
            leaky_efficacy = 0.8, delay_to_immunity = x,
            eligibility = OnSymptomOnset()
        ),
    )
    for make in delays
        f = recorded_effect(make, :immunity_time)
        _, n_doses = f(2.0)
        @test n_doses > 0  # otherwise the test is vacuous
        @test ForwardDiff.derivative(x -> f(x)[1], 2.0) == n_doses
    end
    efficacies = (
        x -> RingVaccination(leaky_efficacy = x),
        x -> MassVaccination(leaky_efficacy = x, eligibility_time = 2.0),
        x -> GroupVaccination(leaky_efficacy = x, eligibility = OnSymptomOnset()),
    )
    for make in efficacies
        f = recorded_effect(make, :vaccine_efficacy)
        _, n_doses = f(0.5)
        @test n_doses > 0
        @test ForwardDiff.derivative(x -> f(x)[1], 0.5) == n_doses
    end
end

# The multi-type analytics accept any number type. A dual dispersion enters
# through `dist_fn`. A dual scale on the offspring mean gives a dual mean matrix,
# so the spectral radius uses power iteration.
@testset "AD through multi-type analytics" begin
    M = [
        1.5 0.6;
        0.5 0.9
    ]
    fdm = central_fdm(5, 1)

    q1(k) = extinction_probability(
        BranchingProcess(M, R -> NegBin(R, k), Exponential(5.0))
    )[1]
    @test ForwardDiff.derivative(q1, 0.5) ≈ fdm(q1, 0.5) rtol = 1.0e-5

    rstar(θ) = reproduction_number(
        BranchingProcess(M, R -> Poisson(θ * R), Exponential(5.0))
    )
    @test ForwardDiff.derivative(rstar, 1.2) ≈ rstar(1.0) rtol = 1.0e-6

    # When the eigenvectors depend on the parameter, the power iteration must
    # still give the right derivative. Equal row sums make `ones` the right
    # eigenvector at the start, which is the case where the iterates' values
    # settle before their derivative parts.
    for M0 in ([1.4 0.1; 0.2 1.3], [1.0 0.5; 0.8 0.7])
        rpow(θ) = reproduction_number(
            BranchingProcess(M0, R -> Poisson(R^θ), Exponential(5.0))
        )
        @test ForwardDiff.derivative(rpow, 1.0) ≈ fdm(rpow, 1.0) rtol = 1.0e-8
    end
    # Dual entries of the matrix. The spectral radii are 1.2 + 0.3√θ and
    # 0.1 + 2√θ, with derivatives 0.15 and 1 at θ = 1.
    rentry(θ) = reproduction_number(
        EpiBranch.MultiTypeOffspring([1.2 0.3θ; 0.3 1.2], R -> Poisson(R))
    )
    @test ForwardDiff.derivative(rentry, 1.0) ≈ 0.15 rtol = 1.0e-10
    rcross(θ) = EpiBranch._spectral_radius([0.1 2.0θ; 2.0 0.1])
    @test ForwardDiff.derivative(rcross, 1.0) ≈ 1.0 rtol = 1.0e-10

    q2(θ) = extinction_probability(
        BranchingProcess(M, R -> Poisson(θ * R), Exponential(5.0))
    )[2]
    @test ForwardDiff.derivative(q2, 1.2) ≈ fdm(q2, 1.2) rtol = 1.0e-5

    # A reducible matrix whose second type reaches no class with R > 1.
    qred(θ) = extinction_probability(
        BranchingProcess([2.0 0.0; 1.0 1.0], R -> Poisson(θ * R), Exponential(5.0))
    )
    @test ForwardDiff.derivative(θ -> qred(θ)[1], 0.9) ≈ fdm(θ -> qred(θ)[1], 0.9) rtol = 1.0e-5
    @test ForwardDiff.derivative(θ -> qred(θ)[2], 0.9) == 0
end

# Reverse-mode Enzyme through the closed-form likelihood of a `ModelSpec` with
# no progression. The extension marks the simulation fallback inactive.
# Enzyme then compiles only the analytical path. As above, Enzyme cannot compile
# the `ModelSpec` construction on Julia 1.10; the test runs from 1.11.
if VERSION >= v"1.11"
    @testset "AD (Enzyme reverse mode)" begin
        sizes_data = [1, 2, 1, 3, 1, 5, 2]
        enzyme = AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse))
        spec(R) = ModelSpec(BranchingProcess(Poisson(R[1])))

        cases = [
            R -> loglikelihood(ChainSizes(sizes_data), spec(R)),
            R -> logpdf(chain_size_distribution(spec(R)), 3),
        ]
        for f in cases
            @test DifferentiationInterface.gradient(f, enzyme, [0.5]) ≈
                DifferentiationInterface.gradient(f, AutoForwardDiff(), [0.5]) rtol = 1.0e-6
        end

        # A spec with no closed form is estimated by simulation, which Enzyme
        # cannot differentiate. The gradient call must throw an error rather than
        # return zero.
        iso = Isolation(delay = Exponential(1.0), duration = Inf)
        simulated(R) = loglikelihood(
            ChainSizes(sizes_data),
            ModelSpec(BranchingProcess(Poisson(R[1])); interventions = [iso]);
            n_runs = 20, rng = StableRNG(1)
        )
        @test_throws ArgumentError DifferentiationInterface.gradient(simulated, enzyme, [0.5])
    end
end

@testset "AD through network and household races (timing gradient)" begin
    progression = [
        Transition(:recovered; from = :infection, delay = 50.0, terminal = true),
    ]
    adjacency = [[2, 5], [1, 3], [2, 4], [3, 5], [4, 1]]
    models = Dict(
        "network" => (
            θ -> ModelSpec(
                NetworkProcess(adjacency, Exponential(θ)); progression = progression
            ), (; n_initial = 1),
        ),
        "household" => (
            θ -> ModelSpec(
                HouseholdProcess([3, 2], Exponential(θ)); progression = progression
            ), (;),
        )
    )
    for (name, (build, opts)) in models
        total(θ) = begin
            state = simulate(build(θ); opts..., rng = StableRNG(11))
            sum(ind.infection_time for ind in individuals(state) if is_infected(ind))
        end
        @testset "$name" begin
            θ0 = 1.0
            dual = simulate(build(ForwardDiff.Dual(θ0, 1.0)); opts..., rng = StableRNG(11))
            @test EpiBranch._timetype(dual) <: ForwardDiff.Dual
            grad = ForwardDiff.derivative(total, θ0)
            h = 1.0e-6
            fd = (total(θ0 + h) - total(θ0 - h)) / (2h)
            @test isfinite(grad)
            @test isapprox(grad, fd; rtol = 1.0e-4)
        end
    end
end

@testset "AD through mixing and community-hazard races (timing gradient)" begin
    progression = [Transition(:recovered; from = :infection, rate = 1.0, terminal = true)]
    band = (rng, ind) -> (ind.state[:g] = ind.id <= 20 ? 1 : 2)
    contacts = [3.0 0.5; 0.5 1.0]
    mixing(θ) = ModelSpec(
        MixingProcess(;
            population = Population([20, 20]), mixing_by = (:g,),
            mixing = FrequencyDependent(θ .* contacts; groups = [(1,), (2,)])
        ); progression, attributes = band
    )
    pair_rate(θ) = ModelSpec(
        MixingProcess(;
            population_size = 40, mixing_by = (:g,), rate = mixing_rate(θ .* contacts, [20, 20])
        ); progression, attributes = band
    )
    quiet = [Transition(:recovered; from = :infection, delay = 50.0, terminal = true)]
    household(hazard) = θ -> ModelSpec(
        HouseholdProcess([3, 2], Exponential(1.0); introductions = IntroductionHazard(rate = hazard(θ), until = 20.0));
        progression = quiet
    )
    network(hazard) = θ -> ModelSpec(
        NetworkProcess([[2], [1, 3], [2]], Exponential(1.0); introductions = IntroductionHazard(rate = hazard(θ), until = 20.0));
        progression = quiet
    )
    cases = [
        ("FrequencyDependent mixing", mixing, 2.0, (; n_initial = 1, max_time = 15.0)),
        ("mixing_rate", pair_rate, 2.0, (; n_initial = 1, max_time = 15.0)),
        ("household, external rate", household(θ -> θ), 0.05, (;)),
        ("household, external distribution", household(θ -> Exponential(inv(θ))), 0.05, (;)),
        ("household, external rate per person", household(θ -> fill(θ, 5)), 0.05, (;)),
        ("household, external schedule", household(θ -> Steps([5.0], [θ, 2θ])), 0.05, (;)),
        ("household, external function", household(θ -> (j -> j * θ)), 0.05, (;)),
        ("network, external rate", network(θ -> θ), 0.05, (;)),
        ("network, external schedule", network(θ -> Steps([5.0], [θ, 2θ])), 0.05, (;)),
        ("network, external function", network(θ -> (j -> j * θ)), 0.05, (;)),
    ]
    for (name, build, θ0, opts) in cases
        total(θ) = begin
            state = simulate(build(θ); opts..., rng = StableRNG(5))
            sum(ind.infection_time for ind in individuals(state) if is_infected(ind))
        end
        @testset "$name" begin
            dual = simulate(build(ForwardDiff.Dual(θ0, 1.0)); opts..., rng = StableRNG(5))
            @test EpiBranch._timetype(dual) <: ForwardDiff.Dual
            @test count(is_infected, individuals(dual)) > 1
            grad = ForwardDiff.derivative(total, θ0)
            h = 1.0e-7
            fd = (total(θ0 + h) - total(θ0 - h)) / (2h)
            @test isfinite(grad) && grad != 0
            @test isapprox(grad, fd; rtol = 1.0e-4)
        end
    end

    @testset "a callable mass-action rate says it runs in Float64" begin
        callable(θ) = ModelSpec(
            MixingProcess(; population_size = 40, mixing_by = (:g,), rate = (a, b) -> θ / 40);
            progression, attributes = band
        )
        @test_throws ArgumentError simulate(
            callable(ForwardDiff.Dual(2.0, 1.0)); n_initial = 1, rng = StableRNG(5)
        )
    end

    @testset "an integer or rational callable mass-action rate is accepted" begin
        spec(rate, prog) = ModelSpec(
            MixingProcess(; population_size = 40, mixing_by = (:g,), rate);
            progression = prog, attributes = band
        )
        @test simulate(
            spec((a, b) -> 0, progression); n_initial = 1, rng = StableRNG(5)
        ) isa Any
        @test simulate(
            spec((a, b) -> 1 // 40, progression); n_initial = 1, rng = StableRNG(5)
        ) isa Any
    end
end

@testset "AD through isolation and tracing delays on every population model" begin
    n = 8
    reach = [[j for j in 1:n if j != i] for i in 1:n]
    adjacency = reach
    builders = Dict(
        "routed network" => process -> RoutedNetwork(
            [RouteWindow(:only; until = (:recovered,), kernel = Exponential(3.0), reach = reach)]
        ),
        "network" => process -> NetworkProcess(adjacency, Exponential(3.0)),
        "household" => process -> HouseholdProcess([4, 4], Exponential(3.0)),
    )
    opts = Dict(
        "routed network" => (; initial_cases = [1]),
        "network" => (; initial_cases = [1]),
        "household" => (; initial_cases = [1, 5]),
    )
    for (name, build) in builders
        function run_model(d, p)
            model = ModelSpec(
                build(nothing);
                progression = [Transition(:recovered; delay = 6.0, terminal = true)],
                attributes = clinical_presentation(
                    incubation_period = LogNormal(1.0, 0.3), prob_asymptomatic = 0.0
                ),
                interventions = [
                    Isolation(delay = Exponential(d), duration = Inf),
                    ContactTracing(probability = p, delay = Exponential(0.5), action = FlagOnly()),
                ]
            )
            return individuals(simulate(model; opts[name]..., rng = StableRNG(1)))
        end
        total_isolation_time(inds) = sum(
            isolation_time(i) for i in inds if is_infected(i) && isfinite(isolation_time(i))
        )

        d0, p0 = 1.0, 0.8
        @testset "$name" begin
            @test count(is_infected, run_model(d0, p0)) > 1
            grad = ForwardDiff.derivative(d -> total_isolation_time(run_model(d, p0)), d0)
            reference = FiniteDifferences.central_fdm(5, 1)(
                d -> total_isolation_time(run_model(d, p0)), d0
            )
            @test grad ≈ reference rtol = 1.0e-6
            # A dual tracing probability runs without error. Its derivative is not
            # asserted because a Bernoulli draw has no pathwise gradient.
            @test ForwardDiff.derivative(
                p -> total_isolation_time(run_model(d0, p)), p0
            ) isa Real
        end
    end
end

@testset "AD through the kernel of a RoutedNetwork" begin
    reach = [[j for j in 1:6 if j != i] for i in 1:6]
    prog = [Transition(:recovered; delay = 6.0, terminal = true)]
    total_time(state) = sum(
        i.infection_time for i in individuals(state) if isfinite(i.infection_time)
    )
    network(r) = total_time(
        simulate(
            ModelSpec(NetworkProcess(reach, Exponential(r)); progression = prog);
            initial_cases = [1], rng = Xoshiro(1)
        )
    )
    routed(r) = total_time(
        simulate(
            ModelSpec(
                RoutedNetwork(
                    [
                        RouteWindow(
                            :only; until = (:recovered,),
                            kernel = Exponential(r), reach = reach
                        ),
                    ]
                ); progression = prog
            );
            initial_cases = [1], rng = Xoshiro(1)
        )
    )
    @test ForwardDiff.derivative(routed, 3.0) ≈ ForwardDiff.derivative(network, 3.0)
end

@testset "a flag for isolation keeps a value the individual's time type cannot hold" begin
    # A dual number on a `Float64` individual, as a closure that captures one
    # hands to `FlagOnly`. Writing the flag does not convert it.
    person = Individual(id = 1)
    dual = ForwardDiff.Dual(4.0, 1.0)
    EpiBranch.flag_for_isolation!(person, 5.0; until = 9.0)
    EpiBranch.flag_for_isolation!(person, 4.0; delay = dual)
    @test EpiBranch.traced_isolation_time(person) == 4.0
    @test person.state[:_traced_isolation_windows] ==
        [(5.0, 9.0, 0.0), (4.0, Inf, dual)]

    # Flags the type can hold are stored in it, whatever they were given as.
    plain = Individual(id = 2)
    EpiBranch.flag_for_isolation!(plain, 3; until = 8, delay = 1 // 2)
    @test plain.state[:_traced_isolation_windows] isa Vector{NTuple{3, Float64}}
    @test EpiBranch._traced_isolation_at(plain, 2.0) == 3.5
    @test EpiBranch.traced_isolation_until(plain) == 8.0
end
