# HouseholdFinalStatuses / loglikelihood: the likelihood of who ended up
# infected, with no infection times, under a community hazard and a
# within-household kernel.
#
# A household of two is small enough to write every final-set probability by
# hand (Ball 1986's construction collapses to three terms), so the exact
# formula is the main check; a household of three cross-checks the same
# function against simulated frequencies.

@testset "loglikelihood(::HouseholdFinalStatuses, ...)" begin
    @testset "one person: pure community exposure" begin
        α, T = 0.2, 3.0
        process = HouseholdProcess([1], Exponential(1.0); introductions = IntroductionHazard(rate = α, until = T))
        escape = exp(-α * T)
        @test loglikelihood(HouseholdFinalStatuses([true]), process; window = 2.0) ≈
            log(1 - escape)
        @test loglikelihood(HouseholdFinalStatuses([false]), process; window = 2.0) ≈
            log(escape)
        @test loglikelihood(HouseholdFinalStatuses([missing]), process; window = 2.0) ≈ 0.0
    end

    @testset "two people: matches Ball's construction by hand" begin
        α, T, β, L = 0.15, 4.0, 0.6, 2.0
        process = HouseholdProcess(
            [2], Exponential(1 / β); introductions = IntroductionHazard(rate = α, until = T)
        )
        π_esc = exp(-α * T)       # escapes the community
        q = exp(-β * L)           # escapes a single household-mate's contact

        p_none = π_esc^2
        p_one = π_esc * (1 - π_esc) * q      # one specific member only
        p_both = 1 - p_none - 2 * p_one

        @test loglikelihood(HouseholdFinalStatuses([false, false]), process; window = L) ≈
            log(p_none)
        @test loglikelihood(HouseholdFinalStatuses([true, false]), process; window = L) ≈
            log(p_one)
        @test loglikelihood(HouseholdFinalStatuses([false, true]), process; window = L) ≈
            log(p_one)
        @test loglikelihood(HouseholdFinalStatuses([true, true]), process; window = L) ≈
            log(p_both)

        # marginalising a missing member over its two outcomes recovers the
        # probability of what is actually known
        @test loglikelihood(HouseholdFinalStatuses([true, missing]), process; window = L) ≈
            log(p_one + p_both)
        @test loglikelihood(HouseholdFinalStatuses([missing, missing]), process; window = L) ≈
            0.0
    end

    @testset "complete patterns of a household sum to one" begin
        α, T, β, L = 0.1, 5.0, 0.4, 3.0
        process = HouseholdProcess(
            [3], Exponential(1 / β); introductions = IntroductionHazard(rate = α, until = T)
        )
        total = sum(
            exp(loglikelihood(HouseholdFinalStatuses(collect(pattern)), process; window = L))
                for pattern in Iterators.product(fill((true, false), 3)...)
        )
        @test total ≈ 1.0
    end

    @testset "matches simulated frequencies" begin
        α, T, β, L = 0.08, 6.0, 0.5, 2.0
        n = 40_000
        sizes = fill(3, n)
        spec = ModelSpec(
            HouseholdProcess(sizes, Exponential(1 / β); introductions = IntroductionHazard(rate = α, until = T));
            progression = [Transition(:recovered; from = :infection, delay = L, terminal = true)]
        )
        state = simulate(spec; rng = StableRNG(11))
        infected = reshape(is_infected.(individuals(state)), 3, n)

        process = HouseholdProcess(
            [3], Exponential(1 / β); introductions = IntroductionHazard(rate = α, until = T)
        )
        for pattern in ([true, false, false], [true, true, false], [true, true, true])
            observed = count(k -> infected[:, k] == pattern, 1:n) / n
            expected = exp(
                loglikelihood(HouseholdFinalStatuses(pattern), process; window = L)
            )
            se = sqrt(expected * (1 - expected) / n)
            @test abs(observed - expected) < max(5 * se, 0.002)
        end
    end

    @testset "random window: one infector's contacts share its window" begin
        α, T, β, θ = 0.15, 4.0, 0.3, 5.0
        process = HouseholdProcess(
            [3], Exponential(1 / β); introductions = IntroductionHazard(rate = α, until = T)
        )
        π_esc = exp(-α * T)
        # Only person 1 infected: they escape both household-mates' contacts
        # over one shared window, E[exp(-2βW)] = (1/θ) / (1/θ + 2β) for W ~
        # Exponential(θ), not the square of the single-contact escape.
        shared = (1 / θ) / (1 / θ + 2β)
        expected = log((1 - π_esc) * π_esc^2 * shared)
        pattern = HouseholdFinalStatuses([true, false, false])
        @test loglikelihood(pattern, process; window = Exponential(θ)) ≈ expected
        # the quadrature route (a Gamma with shape 1 is the same law)
        @test loglikelihood(pattern, process; window = Gamma(1.0, θ)) ≈ expected rtol = 1.0e-8
        total = sum(
            exp(loglikelihood(HouseholdFinalStatuses(collect(p)), process; window = Gamma(2.0, 2.5)))
                for p in Iterators.product(ntuple(_ -> (false, true), 3)...)
        )
        @test total ≈ 1.0
    end

    @testset "random window: three people match the closed form" begin
        rate_c, T, θ, k, mean_h = 0.08, 5.0, 1.5, 2.0, 4.0
        process = HouseholdProcess(
            [3], Exponential(mean_h); introductions = IntroductionHazard(rate = rate_c, until = T)
        )
        window = Gamma(k, θ)
        p0 = exp(-rate_c * T)
        q(m) = (1 + θ * m / mean_h)^-k
        # Closed form for exactly two infected, where the pair's contacts on
        # the third person and on each other share each member's window.
        expected = p0 * q(1)^2 * (1 - p0^2 - 2p0 * (1 - p0) * q(2) / q(1))
        pattern = HouseholdFinalStatuses([true, true, false])
        @test exp(loglikelihood(pattern, process; window)) ≈ expected rtol = 1.0e-8
    end

    @testset "random window: shared escapes across households leave the sum unchanged" begin
        intro = IntroductionHazard(rate = 0.1, until = 3.0)
        window = Gamma(2.0, 1.5)
        sizes = [2, 3, 4]
        statuses = [true, false, true, true, false, true, false, true, false]
        inf = [1.0, 0.5, 1.0, 2.0, 0.3, 1.0, 1.0, 0.7, 1.5]
        sus = [1.0, 1.0, 0.4, 1.0, 1.5, 1.0, 0.8, 1.0, 1.0]
        combined = loglikelihood(
            HouseholdFinalStatuses(statuses), HouseholdProcess(sizes, Exponential(2.0); introductions = intro);
            window, infectiousness = inf, susceptibility = sus
        )
        # each household in its own call, so it gets a fresh escape cache
        stops = cumsum(sizes)
        parts = map(eachindex(sizes)) do h
            r = (stops[h] - sizes[h] + 1):stops[h]
            loglikelihood(
                HouseholdFinalStatuses(statuses[r]),
                HouseholdProcess([sizes[h]], Exponential(2.0); introductions = intro);
                window, infectiousness = inf[r], susceptibility = sus[r]
            )
        end
        @test combined ≈ sum(parts)
    end

    @testset "susceptibility and infectiousness shift the probability of spread" begin
        α, T, β, L = 0.1, 4.0, 0.5, 2.0
        process = HouseholdProcess(
            [2], Exponential(1 / β); introductions = IntroductionHazard(rate = α, until = T)
        )
        data = HouseholdFinalStatuses([true, true])
        base = loglikelihood(data, process; window = L)
        less_susceptible = loglikelihood(
            data, process; window = L, susceptibility = [1.0, 0.2]
        )
        less_infectious = loglikelihood(
            data, process; window = L, infectiousness = [0.2, 1.0]
        )
        @test less_susceptible < base
        @test less_infectious < base

        # susceptibility 0 also thins community exposure to nothing, so a
        # fully protected member can never be infected and drops out of the
        # household entirely: the other member's own escape is all that is left
        @test loglikelihood(
            HouseholdFinalStatuses([false, false]), process;
            window = L, susceptibility = [1.0, 0.0]
        ) ≈ -α * T
    end

    @testset "many households sum independently" begin
        α, T, β, L = 0.1, 5.0, 0.4, 2.0
        one = HouseholdProcess([2], Exponential(1 / β); introductions = IntroductionHazard(rate = α, until = T))
        two = HouseholdProcess([2, 3], Exponential(1 / β); introductions = IntroductionHazard(rate = α, until = T))
        a = loglikelihood(HouseholdFinalStatuses([true, false]), one; window = L)
        b = loglikelihood(
            HouseholdFinalStatuses([true, true, missing]),
            HouseholdProcess([3], Exponential(1 / β); introductions = IntroductionHazard(rate = α, until = T));
            window = L
        )
        @test loglikelihood(
            HouseholdFinalStatuses([true, false, true, true, missing]), two; window = L
        ) ≈ a + b
    end

    @testset "reads the window from a ModelSpec's progression" begin
        α, T, β, L = 0.1, 5.0, 0.4, 2.0
        process = HouseholdProcess(
            [3], Exponential(1 / β); introductions = IntroductionHazard(rate = α, until = T)
        )
        m = ModelSpec(
            process;
            progression = [Transition(:recovered; from = :infection, delay = L, terminal = true)]
        )
        data = HouseholdFinalStatuses([true, false, missing])
        @test loglikelihood(data, m) ≈ loglikelihood(data, process; window = L)

        with_iv = ModelSpec(
            process;
            progression = [Transition(:recovered; from = :infection, delay = L, terminal = true)],
            interventions = [Isolation(delay = Exponential(1.0), duration = 1.0)]
        )
        @test_throws ArgumentError loglikelihood(data, with_iv)
    end

    @testset "invalid arguments" begin
        process = HouseholdProcess([2], Exponential(1.0); introductions = IntroductionHazard(rate = 0.1, until = 5.0))
        @test_throws ArgumentError loglikelihood(
            HouseholdFinalStatuses([true]), process; window = 2.0
        )
        @test_throws ArgumentError loglikelihood(
            HouseholdFinalStatuses([true, false]), process;
            window = 2.0, susceptibility = [1.0]
        )

        no_hazard = HouseholdProcess([2], Exponential(1.0))
        @test_throws ArgumentError loglikelihood(
            HouseholdFinalStatuses([true, false]), no_hazard; window = 2.0
        )

        unbounded = HouseholdProcess(
            [2], Exponential(1.0); introductions = IntroductionHazard(rate = 0.1, until = Inf)
        )
        @test_throws ArgumentError loglikelihood(
            HouseholdFinalStatuses([true, false]), unbounded; window = 2.0
        )

        pk = HouseholdProcess(
            [2], PairKernel(ctx -> Exponential(1.0)); introductions = IntroductionHazard(rate = 0.1, until = 5.0)
        )
        @test_throws ArgumentError loglikelihood(
            HouseholdFinalStatuses([true, false]), pk; window = 2.0
        )
    end

    @testset "calendar external hazard" begin
        data = HouseholdFinalStatuses([true, false, false])
        flat = HouseholdProcess(
            [3], Exponential(3.0); introductions = IntroductionHazard(rate = 0.05, until = 10.0)
        )
        steps = HouseholdProcess(
            [3], Exponential(3.0);
            introductions = IntroductionHazard(rate = Steps([5.0], [0.05, 0.05]), until = 10.0)
        )
        @test loglikelihood(data, steps; window = 6.0) ≈
            loglikelihood(data, flat; window = 6.0)
    end
    @testset "interventions through susceptibility_components" begin
        α, T, β, L = 0.1, 5.0, 0.4, 2.0
        process = HouseholdProcess(
            [3], Exponential(1 / β); introductions = IntroductionHazard(rate = α, until = T)
        )
        progression = [Transition(:recovered; from = :infection, delay = L, terminal = true)]
        data = HouseholdFinalStatuses([true, false, missing])
        vaccine = MassVaccination(leaky_efficacy = 0.6, eligibility_time = 0.0)
        m = ModelSpec(process; progression, interventions = [vaccine])
        times = (immunity_time = [-1.0, missing, 0.0],)
        @test loglikelihood(data, m; host_times = times) ≈ loglikelihood(
            data, process; window = L, susceptibility = [0.4, 1.0, 0.4]
        )
        # the times the intervention reads must be supplied
        @test_throws "host_times" loglikelihood(data, m)

        # an infectiousness effect scales the infectiousness of each infector
        blocking = ModelSpec(
            process; progression,
            interventions = [
                MassVaccination(
                    leaky_efficacy = 0.0, infectiousness_efficacy = 0.5, eligibility_time = 0.0
                ),
            ]
        )
        @test loglikelihood(data, blocking; host_times = times) ≈ loglikelihood(
            data, process; window = L, infectiousness = [0.5, 1.0, 0.5]
        )

        # effects the final statuses cannot represent are refused
        late = (immunity_time = [3.0, missing, missing],)
        @test_throws "in place from the start" loglikelihood(data, m; host_times = late)
        waning = ModelSpec(
            process; progression,
            interventions = [
                MassVaccination(
                    leaky_efficacy = 0.6, leaky_waning = dt -> 0.9^dt, eligibility_time = 0.0
                ),
            ]
        )
        @test_throws "in place from the start" loglikelihood(data, waning; host_times = times)
        mixture = ModelSpec(
            process; progression,
            interventions = [
                MassVaccination(
                    leaky_efficacy = 0.6, all_or_nothing_efficacy = 0.5, eligibility_time = 0.0
                ),
            ]
        )
        @test_throws "mixture" loglikelihood(data, mixture; host_times = times)
        @test_throws "changes the infectious window" loglikelihood(
            data, ModelSpec(
                process; progression,
                interventions = [Isolation(delay = Exponential(1.0), duration = Inf)]
            )
        )
        @test_throws ArgumentError loglikelihood(
            data, m; host_times = (immunity_time = [0.0],)
        )
    end
end
