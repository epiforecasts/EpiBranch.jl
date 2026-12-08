# Tests for the CensoredDistributions.jl extension: the distribution of the
# serial interval between a linked pair, and its use with
# `double_interval_censored`. Loading CensoredDistributions.jl and
# ConvolvedDistributions.jl together activates `serial_interval`'s only
# method.

# A contact interval with total hazard 0.5, written as a kernel from outside
# the package would be: it leaves a pair without a contact with probability
# exp(-0.5), and a draw with no contact is `Inf`.
struct _HalfContactKernel <: ContinuousUnivariateDistribution end
Distributions.logccdf(::_HalfContactKernel, t::Real) = t <= 0 ? 0.0 : -0.5 * -expm1(-t)
Distributions.cdf(d::_HalfContactKernel, t::Real) = -expm1(logccdf(d, t))
Distributions.ccdf(d::_HalfContactKernel, t::Real) = exp(logccdf(d, t))
Distributions.logcdf(d::_HalfContactKernel, t::Real) = log(cdf(d, t))
Distributions.pdf(::_HalfContactKernel, t::Real) = t <= 0 ? 0.0 : 0.5 * exp(-t) * exp(-0.5 * -expm1(-t))
Distributions.logpdf(d::_HalfContactKernel, t::Real) = log(pdf(d, t))
function Distributions.quantile(::_HalfContactKernel, p::Real)
    h = -log1p(-p)
    return h >= 0.5 ? Inf : -log1p(-h / 0.5)
end
Base.rand(rng::AbstractRNG, d::_HalfContactKernel) = quantile(d, rand(rng))
Base.minimum(::_HalfContactKernel) = 0.0
Base.maximum(::_HalfContactKernel) = Inf

@testset "Serial interval (CensoredDistributions.jl extension)" begin
    gt = Gamma(5.95, 1 / 0.77)
    incubation = LogNormal(1.6, 0.5)
    clinical = clinical_presentation(incubation_period = incubation)

    @testset "mean is the generation time's: the incubation periods cancel" begin
        spec = ModelSpec(BranchingProcess(NegBin(2.5, 0.16), gt); attributes = clinical)
        state = simulate(spec; n_initial = 5, rng = StableRNG(1))
        infector, infectee = individuals(state)[1], individuals(state)[2]
        si = serial_interval(spec, infector, infectee)
        @test mean(si) ≈ mean(gt)
        # Variances add: the generation time's, and the two incubation
        # periods' through the convolution and the difference alike.
        @test var(si) ≈ var(gt) + 2 * var(incubation)
    end

    @testset "double_interval_censored gives a finite likelihood" begin
        spec = ModelSpec(BranchingProcess(NegBin(2.5, 0.16), gt); attributes = clinical)
        state = simulate(spec; n_initial = 5, rng = StableRNG(1))
        infector, infectee = individuals(state)[1], individuals(state)[2]
        si = serial_interval(spec, infector, infectee)
        obs = double_interval_censored(si; interval = 1, upper = 21.0)
        @test isfinite(logpdf(obs, 6))
        @test 0 < pdf(obs, 6) < 1
    end

    @testset "a bare BranchingProcess has no attributes to read the incubation period from" begin
        # clinical_presentation attaches through ModelSpec's `attributes`; a
        # bare process alone can never supply the incubation period.
        bare = BranchingProcess(NegBin(2.5, 0.16), gt)
        spec = ModelSpec(bare; attributes = clinical)
        state = simulate(spec; n_initial = 2, rng = StableRNG(1))
        infector, infectee = individuals(state)[1], individuals(state)[2]
        @test_throws "needs the incubation period" serial_interval(bare, infector, infectee)
    end

    @testset "NoGenerationTime has no serial interval" begin
        spec = ModelSpec(BranchingProcess(NegBin(2.5, 0.16)); attributes = clinical)
        state = simulate(spec; n_initial = 2, rng = StableRNG(1))
        @test_throws "needs a fixed generation-time distribution" serial_interval(
            spec, individuals(state)[1], individuals(state)[2]
        )
    end

    @testset "a per-case generation time has no general convolution" begin
        spec = ModelSpec(
            BranchingProcess(NegBin(2.5, 0.16), incubation_linked_generation_time());
            attributes = clinical
        )
        state = simulate(spec; n_initial = 5, rng = StableRNG(1))
        @test_throws "not a per-case function" serial_interval(
            spec, individuals(state)[1], individuals(state)[2]
        )
    end

    @testset "a model with no clinical_presentation has no incubation period" begin
        spec = ModelSpec(BranchingProcess(NegBin(2.5, 0.16), gt))
        state = simulate(spec; n_initial = 2, rng = StableRNG(1))
        @test_throws "needs the incubation period" serial_interval(
            spec, individuals(state)[1], individuals(state)[2]
        )
        err = try
            serial_interval(spec, individuals(state)[1], individuals(state)[2])
        catch e
            e
        end
        @test !occursin("realised_serial_intervals", err.msg)
    end

    @testset "a multi-window model has no single generation time" begin
        windows = (
            Infectiousness(NegBin(1.0, 0.5); kernel = gt),
            Infectiousness(NegBin(1.0, 0.5); kernel = gt, name = :other),
        )
        spec = ModelSpec(BranchingProcess(windows...); attributes = clinical)
        state = simulate(spec; n_initial = 2, rng = StableRNG(1))
        @test_throws ArgumentError serial_interval(
            spec, individuals(state)[1], individuals(state)[2]
        )
    end

    @testset "a shared trajectory behind onset and infectiousness matches the simulated intervals" begin
        function draw_trajectory(rng)
            peak_time = rand(rng, Gamma(6.0, 0.7))
            peak = rand(rng, LogNormal(0.0, 0.6))
            clearance = rand(rng, Gamma(8.0, 0.1))
            load = t -> t < peak_time ? peak * t / peak_time :
                peak * exp(-clearance * (t - peak_time))
            return (; load, peak_time, peak)
        end
        function both_follow(rng, ind)
            trajectory = draw_trajectory(rng)
            ind.state[:trajectory] = trajectory.load
            ind.state[:asymptomatic] = trajectory.peak <= 0.8
            ind.state[:incubation_period] = trajectory.peak_time * 0.8 / trajectory.peak
            return nothing
        end
        shared = Infectiousness(
            Poisson(1.0);
            kernel = ind -> HazardKernel(
                t -> 0.4 * EpiBranch.trajectory_value(ind, t); upper = 60.0
            )
        )
        onset_only = Infectiousness(Poisson(1.0); kernel = Exponential(5.0))
        for window in (shared, onset_only)
            spec = ModelSpec(BranchingProcess(window); attributes = both_follow)
            states = simulate(
                spec, 4000; max_generations = 3, max_cases = 3000, rng = StableRNG(1)
            )
            simulated = realised_serial_intervals(states)
            a = Individual(id = 1)
            si = serial_interval(spec, a, a; n_trajectories = 400, rng = StableRNG(2))
            for x in (-2, 0, 3, 6, 10)
                @test cdf(si, x) ≈ mean(simulated .<= x) atol = 0.025
            end
        end
    end

    @testset "a shared trajectory needs at least two draws and an onset" begin
        spec = ModelSpec(
            BranchingProcess(Poisson(1.0), Exponential(5.0));
            attributes = (rng, ind) -> (ind.state[:asymptomatic] = true)
        )
        a = Individual(id = 1)
        @test_throws "n_trajectories" serial_interval(spec, a, a; n_trajectories = 1)
        @test_throws "no draw of the attributes with an onset" serial_interval(spec, a, a)
    end

    @testset "a kernel that leaves pairs without a contact is conditioned on one" begin
        profile = ProfileKernel(0.5, Gamma(4.0, 1.0))
        hazard = HazardKernel(t -> 0.5 * pdf(Gamma(4.0, 1.0), t))
        a = Individual(id = 1)
        fixed(k) = serial_interval(
            ModelSpec(BranchingProcess(Poisson(1.0), k); attributes = clinical), a, a
        )
        @test cdf(fixed(profile), 200.0) ≈ 1.0 atol = 1.0e-3
        @test cdf(fixed(hazard), 200.0) ≈ 1.0 atol = 1.0e-3
        @test cdf(fixed(profile), 3.0) ≈ cdf(fixed(hazard), 3.0) rtol = 1.0e-5
        @test all(isfinite, rand(StableRNG(1), fixed(profile), 2000))
        @test all(isfinite, rand(StableRNG(1), truncated(profile, 0.0, Inf), 2000))
        with_incubation = (rng, ind) -> (ind.state[:incubation_period] = rand(rng, incubation))
        spec = ModelSpec(
            BranchingProcess(Infectiousness(Poisson(1.0); kernel = ind -> profile));
            attributes = with_incubation
        )
        si = serial_interval(spec, a, a; n_trajectories = 50, rng = StableRNG(1))
        @test cdf(si, 200.0) ≈ 1.0 atol = 1.0e-3
        @test all(isfinite, rand(StableRNG(2), si, 2000))
    end

    @testset "a kernel written elsewhere, conditioned on a contact, draws no Inf" begin
        given_contact = Base.get_extension(EpiBranch, :EpiBranchCensoredDistributionsExt)._given_contact
        # contact by time t with probability 1 - exp(-0.5 * (1 - exp(-t)))
        kern = _HalfContactKernel()
        conditioned = given_contact(kern)
        draws = rand(StableRNG(3), conditioned, 4000)
        @test all(isfinite, draws)
        @test cdf(conditioned, 1.0) ≈ cdf(kern, 1.0) / cdf(kern, Inf)
        @test mean(draws .<= 1.0) ≈ cdf(conditioned, 1.0) atol = 0.03
    end
end
