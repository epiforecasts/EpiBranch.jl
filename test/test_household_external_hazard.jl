@testset "External hazard that differs between people" begin
    sir = [Transition(:recovered; from = :infection, delay = 5.0, terminal = true)]
    sizes = fill(4, 10)
    arm = [fill(0.01, 20); fill(0.005, 20)]

    @testset "a vector or a function of the person is accepted" begin
        @test HouseholdProcess(
            sizes, Exponential(3.0); introductions = IntroductionHazard(rate = arm, until = 60.0)
        ) isa HouseholdProcess
        @test HouseholdProcess(
            sizes, Exponential(3.0); introductions = IntroductionHazard(rate = j -> arm[j], until = 60.0)
        ) isa HouseholdProcess
        @test HouseholdProcess(
            sizes, Exponential(3.0);
            introductions = IntroductionHazard(rate = [fill(Exponential(100.0), 20); fill(0.005, 20)], until = 60.0)
        ) isa HouseholdProcess
        @test_throws DimensionMismatch HouseholdProcess(
            sizes, Exponential(3.0); introductions = IntroductionHazard(rate = arm[1:39], until = 60.0)
        )
        @test_throws ArgumentError HouseholdProcess(
            sizes, Exponential(3.0); introductions = IntroductionHazard(rate = [arm[1:39]; -1.0], until = 60.0)
        )
        # a function is checked for every person at construction, as a vector's
        # entries already are, rather than only once the model is simulated
        @test_throws ArgumentError HouseholdProcess(
            sizes, Exponential(3.0); introductions = IntroductionHazard(rate = j -> "not a hazard", until = 60.0)
        )
    end

    @testset "community_end must be non-negative, Inf allowed" begin
        for bad in (-5.0, NaN)
            @test_throws ArgumentError HouseholdProcess(
                fill(3, 5), Exponential(2.0); introductions = IntroductionHazard(rate = 0.01, until = bad)
            )
        end
        for until in (Inf, 0.0)
            process = HouseholdProcess(
                fill(3, 5), Exponential(2.0);
                introductions = IntroductionHazard(rate = 0.01, until = until)
            )
            @test only(introductions(process)).until == until
        end
    end

    @testset "the same rate for everyone matches the shared rate" begin
        shared = ModelSpec(
            HouseholdProcess(sizes, Exponential(3.0); introductions = IntroductionHazard(rate = 0.02, until = 30.0));
            progression = sir
        )
        for source in (fill(0.02, 40), j -> 0.02)
            per_person = ModelSpec(
                HouseholdProcess(
                    sizes, Exponential(3.0); introductions = IntroductionHazard(rate = source, until = 30.0)
                );
                progression = sir
            )
            a = simulate(shared; rng = StableRNG(3))
            b = simulate(per_person; rng = StableRNG(3))
            @test [i.infection_time for i in individuals(a)] ==
                [i.infection_time for i in individuals(b)]
            data = household_infections(a, shared)
            @test loglikelihood(data, per_person) ≈ loglikelihood(data, shared)
        end
    end

    @testset "each person's term is their own rate's" begin
        α = (0.03, 0.01)
        model = ModelSpec(
            HouseholdProcess(
                fill(4, 400), Exponential(3.0);
                introductions = IntroductionHazard(rate = j -> j <= 800 ? α[1] : α[2], until = 30.0)
            );
            progression = sir
        )
        data = household_infections(simulate(model; rng = StableRNG(11)), model)
        layout = compile_household_pairs(data; external_hazard = 0.1)
        per_arm = [
            pairwise_surv_loglik_by_component(
                Exponential(3.0), data, layout; external_hazard = a
            ) for a in α
        ]
        mixed = pairwise_surv_loglik_by_component(
            Exponential(3.0), data, layout; external_hazard = EpiBranch._external_hazard(model.process)
        )
        @test mixed[1:200] ≈ per_arm[1][1:200]
        @test mixed[201:400] ≈ per_arm[2][201:400]
        @test loglikelihood(data, model) ≈ sum(mixed)
    end

    @testset "a person with no external hazard is never infected from outside" begin
        # Only the first household meets the community; the rest have no index
        # case and stay uninfected.
        model = ModelSpec(
            HouseholdProcess(
                sizes, Exponential(3.0);
                introductions = IntroductionHazard(rate = [fill(0.5, 4); zeros(36)], until = 30.0)
            );
            progression = sir
        )
        state = simulate(model; rng = StableRNG(5))
        @test any(is_infected, individuals(state)[1:4])
        @test !any(is_infected, individuals(state)[5:end])
        data = household_infections(state, model)
        @test isfinite(loglikelihood(data, model))
    end

    @testset "round trip recovers the difference between arms" begin
        # A cluster-randomised design: half the households have their community
        # hazard reduced by a rate ratio, which the likelihood recovers along
        # with the baseline rate and the within-household kernel.
        n = 3000
        true_θ = [log(3.0), log(0.02), log(0.5)]
        in_arm = [h > n ÷ 2 for h in 1:n for _ in 1:4]
        hazard(θ) = exp(θ[2]) .* ifelse.(in_arm, exp(θ[3]), 1.0)
        model = ModelSpec(
            HouseholdProcess(
                fill(4, n), Exponential(3.0);
                introductions = IntroductionHazard(rate = hazard(true_θ), until = 30.0)
            );
            progression = sir
        )
        data = household_infections(simulate(model; rng = StableRNG(17)), model)
        layout = compile_household_pairs(data; external_hazard = 0.1)
        g(θ) = pairwise_surv_loglik(
            Exponential(exp(θ[1])), data, layout; external_hazard = hazard(θ)
        )
        θhat = copy(true_θ)
        for _ in 1:20
            θhat -= ForwardDiff.hessian(g, θhat) \ ForwardDiff.gradient(g, θhat)
        end
        cov = inv(-ForwardDiff.hessian(g, θhat))
        se = [sqrt(cov[k, k]) for k in eachindex(θhat)]
        @test all(abs.(θhat .- true_θ) .< 3 .* se)
    end

    @testset "a vector hazard scales linearly, not quadratically, with the population" begin
        # Preparing the vector hazard once per simulation, rather than once
        # per household, keeps the cost linear in population size rather
        # than quadratic: a 4x larger population should cost ~4x, not ~16x.
        function bytes_for(n)
            model = ModelSpec(
                HouseholdProcess(
                    fill(1, n), Exponential(1.0);
                    introductions = IntroductionHazard(rate = fill(0.001, n), until = 100.0)
                );
                progression = sir
            )
            simulate(model; rng = StableRNG(1))
            return @allocated simulate(model; rng = StableRNG(2))
        end
        small = bytes_for(1000)
        large = bytes_for(4000)
        @test large < 8 * small
    end
end

@testset "External hazard following a calendar schedule" begin
    sir = [Transition(:recovered; from = :infection, delay = 5.0, terminal = true)]
    # single-member households: with no household-mate to infect, every
    # infection is a community one, which isolates the calendar term
    sizes = fill(1, 200)

    @testset "a schedule with one value everywhere matches the shared rate" begin
        α = 0.02
        shared = ModelSpec(
            HouseholdProcess(sizes, Exponential(3.0); introductions = IntroductionHazard(rate = α, until = 30.0));
            progression = sir
        )
        scheduled = ModelSpec(
            HouseholdProcess(
                sizes, Exponential(3.0);
                introductions = IntroductionHazard(rate = Steps([10.0], [α, α]), until = 30.0)
            );
            progression = sir
        )
        data = household_infections(simulate(shared; rng = StableRNG(7)), shared)
        @test loglikelihood(data, scheduled) ≈ loglikelihood(data, shared)
    end

    @testset "a changing rate is read off a weekly calendar" begin
        # a community hazard of 0.002 per day for the first week and 0.0005
        # afterwards
        model = ModelSpec(
            HouseholdProcess(
                sizes, Exponential(1.0);
                introductions = IntroductionHazard(rate = Steps([7.0], [0.002, 0.0005]), until = 30.0)
            );
            progression = sir
        )
        state = simulate(model; rng = StableRNG(1))
        @test any(is_infected, individuals(state))
        data = household_infections(state, model)
        @test isfinite(loglikelihood(data, model))
    end

    @testset "a schedule can differ between people, as a vector or a function" begin
        # two clusters whose community incidence peaks at different times, as the
        # clusters of a multi-site trial would
        early = Steps([7.0], [0.01, 0.002])
        late = Steps([14.0], [0.002, 0.01])
        for source in ([fill(early, 100); fill(late, 100)], j -> j <= 100 ? early : late)
            model = ModelSpec(
                HouseholdProcess(
                    sizes, Exponential(3.0); introductions = IntroductionHazard(rate = source, until = 30.0)
                );
                progression = sir
            )
            data = household_infections(simulate(model; rng = StableRNG(13)), model)
            layout = compile_household_pairs(data; external_hazard = 0.1)
            per_schedule = [
                pairwise_surv_loglik_by_component(
                    Exponential(3.0), data, layout; external_hazard = s
                ) for s in (early, late)
            ]
            mixed = pairwise_surv_loglik_by_component(
                Exponential(3.0), data, layout;
                external_hazard = EpiBranch._external_hazard(model.process)
            )
            @test mixed[1:100] ≈ per_schedule[1][1:100]
            @test mixed[101:200] ≈ per_schedule[2][101:200]
            @test loglikelihood(data, model) ≈ sum(mixed)
        end
    end

    @testset "a mass-action hazard works through the model's own loglikelihood" begin
        # households {1, 2} and {3}: 1 and 3 are simultaneous community index
        # cases, conditioned on; 1 is infectious over (0, 3] and 2 is never
        # infected, exposed to both the household kernel and the wider
        # community's mass action. compile_household_pairs must build a layout
        # with explain_index = false for this source, because it has nothing
        # infectious before the first case to explain one, or loglikelihood
        # throws on every call.
        β, N = 0.6, 3
        data = HouseholdInfections(
            [1, 1, 2], [0.0, NaN, 0.0], [0.0, NaN, 0.0],
            [3.0, Inf, 3.0], [true, false, true]; community_end = 5.0
        )
        model = HouseholdProcess(
            [2, 1], Exponential(2.0);
            introductions = IntroductionHazard(rate = MassActionHazard(; transmission_rate = β, population_size = N), until = 5.0)
        )
        @test loglikelihood(data, model) ≈
            pairwise_surv_loglik(
            model.kernel, data; external_hazard = EpiBranch._external_hazard(model)
        )
    end
end
