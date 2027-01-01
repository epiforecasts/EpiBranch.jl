using Distributions
using StableRNGs
using ForwardDiff
using EpiBranch: cumhazard, hazard, loghazard

@testset "ProfileKernel" begin
    profile = Gamma(2.0, 2.0)
    β = 0.7
    k = ProfileKernel(β, profile)

    @testset "agrees with a HazardKernel of the same hazard" begin
        reference = HazardKernel(t -> β * pdf(profile, t); upper = 200.0)
        for τ in (0.3, 1.0, 4.0, 12.0)
            @test logccdf(k, τ) ≈ logccdf(reference, τ) rtol = 1.0e-6
            @test loghazard(k, τ) ≈ loghazard(reference, τ)
            @test logpdf(k, τ) ≈ logpdf(reference, τ) rtol = 1.0e-6
        end
        for lp in (-0.1, -0.4, -0.69)
            @test invlogccdf(k, lp) ≈ invlogccdf(reference, lp) rtol = 1.0e-5
        end
    end

    @testset "draws: no contact with probability exp(-β), otherwise the conditional law" begin
        rng = StableRNG(1)
        draws = [rand(rng, k) for _ in 1:40_000]
        @test mean(isinf, draws) ≈ exp(-β) atol = 0.01
        finite = filter(isfinite, draws)
        total = 1 - exp(-β)
        for τ in (1.0, 3.0, 8.0)
            @test mean(<=(τ), finite) ≈ cdf(k, τ) / total atol = 0.01
        end
        @test invlogccdf(k, -β - 0.1) == Inf
        @test quantile(k, 0.99) == Inf
    end

    @testset "zero before the window opens, the total at infinity" begin
        @test cumhazard(k, 0.0) == 0
        @test cumhazard(k, -1.0) == 0
        @test cumhazard(k, Inf) == β
        @test hazard(k, 0.0) == 0
    end

    @testset "derivatives in time and in β" begin
        τ = 3.0
        @test ForwardDiff.derivative(t -> logccdf(k, t), τ) ≈ -hazard(k, τ)
        @test ForwardDiff.derivative(b -> logccdf(ProfileKernel(b, profile), τ), β) ≈
            -cdf(profile, τ)
    end

    @testset "derivatives in a profile parameter and the time together" begin
        h = 1.0e-6
        for make in (μ -> LogNormal(μ, 0.5), μ -> Weibull(μ, 3.0))
            f(p) = logccdf(ProfileKernel(1.0, make(p[1])), p[2])
            g = ForwardDiff.gradient(f, [1.5, 2.0])
            @test g[1] ≈ (f([1.5 + h, 2.0]) - f([1.5 - h, 2.0])) / 2h rtol = 1.0e-4
            @test g[2] ≈ (f([1.5, 2.0 + h]) - f([1.5, 2.0 - h])) / 2h rtol = 1.0e-4
        end
        # second derivatives, against the cdf taken through ForwardDiff directly
        g(p) = logccdf(ProfileKernel(1.0, LogNormal(p[1], 0.5)), p[2])
        reference(p) = -cdf(LogNormal(p[1], 0.5), p[2])
        @test ForwardDiff.hessian(g, [1.5, 2.0]) ≈ ForwardDiff.hessian(reference, [1.5, 2.0])
        q(t) = logccdf(ProfileKernel(1.0, Gamma(2.0, 2.0)), t)
        @test ForwardDiff.derivative(t -> ForwardDiff.derivative(q, t), 3.0) ≈
            -pdf(Gamma(2.0, 2.0), 3.0) * (1 / 3.0 - 1 / 2.0)
    end

    @testset "derivatives in a Gamma profile's own parameters" begin
        central(f, x; h = 1.0e-5) = (f(x + h) - f(x - h)) / 2h
        scale(θ) = logccdf(ProfileKernel(0.4, Gamma(4.0, θ)), 3.0)
        shape(a) = logccdf(ProfileKernel(0.4, Gamma(a, 1.0)), 3.0)
        @test ForwardDiff.derivative(scale, 1.0) ≈ central(scale, 1.0) rtol = 1.0e-6
        @test ForwardDiff.derivative(shape, 4.0) ≈ central(shape, 4.0) rtol = 1.0e-6
        # the value with derivatives is the value without them
        @test ForwardDiff.value(scale(ForwardDiff.Dual(1.0, 1.0))) == scale(1.0)
        second(θ) = ForwardDiff.derivative(scale, θ)
        @test ForwardDiff.derivative(second, 1.0) ≈ central(second, 1.0) rtol = 1.0e-6
    end

    @testset "draws are differentiable with a Gamma profile" begin
        central(f, x; h = 1.0e-5) = (f(x + h) - f(x - h)) / 2h
        in_β(b) = invlogccdf(ProfileKernel(b, Gamma(4.0, 1.0)), -0.2)
        in_scale(θ) = invlogccdf(ProfileKernel(0.4, Gamma(4.0, θ)), -0.2)
        in_target(lp) = invlogccdf(ProfileKernel(0.4, Gamma(4.0, 1.0)), lp)
        @test ForwardDiff.derivative(in_β, 0.4) ≈ central(in_β, 0.4) rtol = 1.0e-6
        @test ForwardDiff.derivative(in_scale, 1.0) ≈ central(in_scale, 1.0) rtol = 1.0e-6
        @test ForwardDiff.derivative(in_target, -0.2) ≈ central(in_target, -0.2) rtol = 1.0e-6
        @test in_β(0.4) == quantile(Gamma(4.0, 1.0), 0.5)
        stepped(b) = invlogccdf(
            EpiBranch._CalendarScaledKernel(ProfileKernel(b, Gamma(4.0, 1.0)), Steps([10.0], [1.0, 0.5]), 3.0),
            -0.3
        )
        @test ForwardDiff.derivative(stepped, 0.4) ≈ central(stepped, 0.4) rtol = 1.0e-6
    end

    @testset "second derivatives of draws, in every parameter at once" begin
        central(f, x; h = 1.0e-4) = (f(x + h) - f(x - h)) / 2h
        slope(f) = x -> ForwardDiff.derivative(f, x)
        in_β(b) = invlogccdf(ProfileKernel(b, Gamma(4.0, 1.0)), -0.2)
        in_μ(μ) = invlogccdf(ProfileKernel(0.4, LogNormal(μ, 0.5)), -0.2)
        @test slope(slope(in_β))(0.4) ≈ central(slope(in_β), 0.4) rtol = 1.0e-6
        # the median of LogNormal(μ, σ) is exp(μ), its own second derivative
        @test slope(slope(in_μ))(1.0) ≈ exp(1.0) rtol = 1.0e-10
        draw(v) = invlogccdf(ProfileKernel(v[1], Gamma(4.0, v[2])), v[3])
        x = [0.4, 1.0, -0.2]
        gradient(v) = ForwardDiff.gradient(draw, v)
        reference = reduce(hcat, (gradient(x .+ 1.0e-5 .* e) .- gradient(x .- 1.0e-5 .* e)) ./ 2.0e-5 for e in eachcol([1.0 0 0; 0 1 0; 0 0 1]))
        @test ForwardDiff.hessian(draw, x) ≈ reference rtol = 1.0e-5
    end

    @testset "derivatives through other profiles built on incomplete gamma or beta functions" begin
        central(f, x; h = 1.0e-5) = (f(x + h) - f(x - h)) / 2h
        slope(f) = x -> ForwardDiff.derivative(f, x)
        cases = (
            (b -> invlogccdf(ProfileKernel(b, Erlang(4, 1.0)), -0.2), 0.4),
            (s -> cumhazard(ProfileKernel(0.4, InverseGamma(4.0, s)), 0.7), 1.3),
            (ν -> cumhazard(ProfileKernel(0.4, Chisq(ν)), 3.0), 4.0),
            (a -> cumhazard(ProfileKernel(0.4, Beta(a, 3.0)), 0.3), 2.0),
            (a -> invlogccdf(ProfileKernel(0.4, Beta(a, 3.0)), -0.2), 2.0),
        )
        for (f, x) in cases
            @test slope(f)(x) ≈ central(f, x) rtol = 1.0e-6
            @test slope(slope(f))(x) ≈ central(slope(f), x) rtol = 1.0e-5
        end
        # past the end of a bounded support the hazard has all been spent
        @test slope(a -> cumhazard(ProfileKernel(0.4, Beta(a, 3.0)), 1.5))(2.0) == 0
    end

    @testset "derivatives through a shifted profile, a mixture and Chi" begin
        central(f, x; h = 1.0e-5) = (f(x + h) - f(x - h)) / 2h
        slope(f) = x -> ForwardDiff.derivative(f, x)
        mix(θ) = MixtureModel([Gamma(4.0, θ), Gamma(2.0, 1.0)], [0.5, 0.5])
        cases = (
            (θ -> cumhazard(ProfileKernel(0.4, Gamma(4.0, θ) + 2.0), 5.0), 1.0),
            (θ -> invlogccdf(ProfileKernel(0.4, Gamma(4.0, θ) + 2.0), -0.2), 1.0),
            (c -> cumhazard(ProfileKernel(0.4, Gamma(4.0, 1.0) + c), 5.0), 2.0),
            (ν -> cumhazard(ProfileKernel(0.4, Chi(ν)), 1.5), 3.0),
            (θ -> cumhazard(ProfileKernel(0.4, mix(θ)), 3.0), 1.0),
            (θ -> invlogccdf(ProfileKernel(0.4, mix(θ)), -0.2), 1.0),
        )
        for (f, x) in cases
            @test slope(f)(x) ≈ central(f, x) rtol = 1.0e-6
            @test ForwardDiff.value(f(ForwardDiff.Dual(x, 1.0))) ≈ f(x) rtol = 1.0e-12
        end
    end

    @testset "a window that closes before the profile starts holds no contact" begin
        kernel = ProfileKernel(3.0, Gamma(4.0, 0.5) + 2.0)
        @test rand(StableRNG(1), truncated(kernel, 0.0, 1.0)) == Inf
        timing = transmission_timing(kernel; offspring = Poisson(1.5), infectious_period = Uniform(0.5, 1.5))
        model = ModelSpec(BranchingProcess(timing.window); progression = timing.progression)
        states = simulate(model, 50; max_cases = 500, rng = StableRNG(1))
        infected_after_recovery = 0
        for state in states, ind in state.individuals
            ind.parent_id == 0 && continue
            parent = state.individuals[ind.parent_id]
            ind.infection_time >= parent.state[:recovered_time] && isfinite(ind.infection_time) &&
                (infected_after_recovery += 1)
        end
        @test infected_after_recovery == 0
    end

    @testset "a profile whose cdf takes dual numbers keeps its own" begin
        central(f, x; h = 1.0e-5) = (f(x + h) - f(x - h)) / 2h
        mixed(w) = logccdf(ProfileKernel(0.4, MixtureModel([Gamma(4.0, 1.0), Gamma(2.0, 1.0)], [w, 1 - w])), 3.0)
        @test ForwardDiff.derivative(mixed, 0.3) ≈ central(mixed, 0.3) rtol = 1.0e-6
    end

    @testset "under a smooth calendar, a contact that never happens is Inf" begin
        calendar = Seasonal(amplitude = 0.3, peak_day = 10.0)
        kernel = PairKernel(ctx -> ProfileKernel(0.4, Gamma(4.0, 1.0)); calendar)
        model = ModelSpec(
            HouseholdProcess(fill(4, 30), kernel; introductions = IntroductionHazard(rate = 0.005, until = 60.0))
        )
        state = simulate(model; rng = StableRNG(3))
        @test count(isfinite, infections(state, model).infection_time) > 0
    end

    @testset "under a calendar with no bound, a contact that never happens ends" begin
        calls = Ref(0)
        calendar = t -> (calls[] += 1; 1 + 0.3cos(2π * (t - 10) / 365.2425))
        scaled = EpiBranch._CalendarScaledKernel(ProfileKernel(0.4, LogNormal(1.6, 0.5)), calendar, 3.0)
        @test invlogccdf(scaled, -1.0) == Inf
        # the search stops where the profile's hazard has run out, not
        # where its density underflows a billion days later
        @test calls[] < 100_000
        τ = invlogccdf(scaled, -0.2)
        @test cumhazard(scaled, τ) ≈ 0.2 rtol = 1.0e-5
        # likewise with derivatives in a profile parameter
        calls[] = 0
        in_μ(μ) = invlogccdf(EpiBranch._CalendarScaledKernel(ProfileKernel(0.4, LogNormal(μ, 0.5)), calendar, 3.0), -1.0)
        @test ForwardDiff.derivative(in_μ, 1.6) == 0
        @test calls[] < 100_000
    end

    @testset "under a smooth calendar, a profile that starts late keeps its hazard" begin
        calendar = Seasonal(amplitude = 0.3, peak_day = 10.0)
        late = ProfileKernel(2.0, Uniform(20.0, 20.5))
        reference = HazardKernel(t -> 2.0 * pdf(Uniform(20.0, 20.5), t); onset = 20.0, upper = 100.0)
        scaled(k) = EpiBranch._CalendarScaledKernel(k, calendar, 3.0)
        @test minimum(late) == 20.0
        @test cumhazard(scaled(late), 30.0) ≈ cumhazard(scaled(reference), 30.0) rtol = 1.0e-6
        @test invlogccdf(scaled(late), -1.0) ≈ invlogccdf(scaled(reference), -1.0) rtol = 1.0e-6
    end

    @testset "under a smooth calendar, a heavy tail beyond the total hazard is Inf" begin
        calendar = Seasonal(amplitude = 0.3, peak_day = 10.0)
        heavy = EpiBranch._CalendarScaledKernel(ProfileKernel(0.4, Pareto(1.0, 1.0)), calendar, 3.0)
        @test invlogccdf(heavy, -1.0) == Inf
        # opening near the calendar's trough, the total falls short of the
        # bound, and a target between the two is never reached either
        for profile in (Pareto(1.0, 1.0), LogNormal(1.0, 0.5))
            trough = EpiBranch._CalendarScaledKernel(ProfileKernel(0.4, profile), calendar, 190.0)
            @test invlogccdf(trough, -0.3) == Inf
            τ = invlogccdf(trough, -0.1)
            @test cumhazard(trough, τ) ≈ 0.1 rtol = 1.0e-5
        end
    end

    @testset "under a smooth calendar, hazard far out in a HazardKernel is reached" begin
        # quadrature over [0, Inf) misses the narrow bump at day 200, so only
        # a search from the onset finds the contact
        calendar = Seasonal(amplitude = 0.3, peak_day = 10.0)
        late = HazardKernel(t -> exp(-t) + 5 * pdf(Normal(200.0, 1.0), t); upper = 400.0)
        scaled = EpiBranch._CalendarScaledKernel(late, calendar, 3.0)
        τ = invlogccdf(scaled, -2.0)
        @test 190.0 < τ < 210.0
        @test cumhazard(scaled, τ) ≈ 2.0 rtol = 1.0e-5
    end

    @testset "a household fit from it is differentiable in β" begin
        model = ModelSpec(
            HouseholdProcess(fill(4, 30), k; introductions = IntroductionHazard(rate = 0.005, until = 60.0))
        )
        state = simulate(model; rng = StableRNG(3))
        data = infections(state, model)
        layout = compile_contact_pairs(data; external_hazard = 0.005)
        ll(b) = pairwise_surv_loglik(ProfileKernel(b, profile), data, layout; external_hazard = 0.005)
        @test isfinite(ll(β))
        h = 1.0e-5
        @test ForwardDiff.derivative(ll, β) ≈ (ll(β + h) - ll(β - h)) / 2h rtol = 1.0e-4
        # and in an infection time, through the Gamma profile's cdf
        t0 = data.infection_time
        i = findfirst(j -> isfinite(t0[j]) && !data.is_index[j], eachindex(t0))
        function ll_time(x)
            t = convert(Vector{typeof(x)}, copy(t0))
            t[i] = x
            d = HouseholdInfections(data.household_of, t, t, convert(Vector{typeof(x)}, data.removal_time), data.is_index; community_end = 60.0)
            return pairwise_surv_loglik(k, d, compile_contact_pairs(d; external_hazard = 0.005); external_hazard = 0.005)
        end
        @test ForwardDiff.derivative(ll_time, t0[i]) ≈ (ll_time(t0[i] + h) - ll_time(t0[i] - h)) / 2h rtol = 1.0e-4
    end

    @testset "arguments are checked" begin
        @test_throws ArgumentError ProfileKernel(-0.1, profile)
        @test_throws ArgumentError ProfileKernel(Inf, profile)
        @test_throws ArgumentError ProfileKernel(0.5, Normal(0, 1))
    end
end
