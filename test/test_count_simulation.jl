using EpiBranch, Distributions, Random, StableRNGs, Statistics, DataFrames

@testset "Count-level simulation" begin
    gt = DiscreteNonParametric(1:3, [0.3, 0.5, 0.2])
    count_run(model; n_initial = 4, max_time, rng) = simulate(
        model; n_initial, max_time, max_cases = nothing, max_generations = nothing, rng
    )
    individual_run(model; n_initial = 4, max_time, rng) = simulate(
        model; n_initial, stopping_rules = [MaxTime(Float64(max_time))], rng
    )

    # Daily infections, padded to `T + 1` days.
    function daily(state, T)
        counts = zeros(Int, T + 1)
        for ind in individuals(state)
            get(ind.state, :infected, false) || continue
            counts[Int(ind.infection_time) + 1] += 1
        end
        return counts
    end

    # The offspring of each infector by lag, for infectors whose offspring are
    # complete by `T`.
    function offspring_by_lag(state, T, L)
        people = individuals(state)
        by_lag = zeros(Int, length(people), L)
        for ind in people
            ind.parent_id == 0 && continue
            lag = Int(ind.infection_time - people[ind.parent_id].infection_time)
            by_lag[ind.parent_id, lag] += 1
        end
        return by_lag[[i for i in eachindex(people) if people[i].infection_time <= T - L], :]
    end

    function compare(model, T, L, n)
        counts = zeros(Int, n, T + 1, 2)
        offspring = (zeros(Int, 0, L), zeros(Int, 0, L))
        for i in 1:n, (j, run) in enumerate((count_run, individual_run))
            state = run(model; max_time = T, rng = StableRNG(1000 * j + i))
            counts[i, :, j] = daily(state, T)
            offspring = Base.setindex(offspring, vcat(offspring[j], offspring_by_lag(state, T, L)), j)
        end
        return counts, offspring
    end

    # Correlation across lags of one infector's offspring when the offspring
    # number has mean `R` and variance `V` and is split over the lags by
    # `weights`. Each simulation is compared with this value rather than with
    # the other simulation, whose sampling error is large with a heavy tail.
    function split_correlation(R, V, weights)
        v = [w * R + w^2 * (V - R) for w in weights]
        return [
            i == j ? 1.0 : weights[i] * weights[j] * (V - R) / sqrt(v[i] * v[j])
                for i in eachindex(weights), j in eachindex(weights)
        ]
    end

    function check_agreement(model, T, L, n; reference = nothing, atol = 0.05)
        counts, offspring = compare(model, T, L, n)
        a, b = counts[:, :, 1], counts[:, :, 2]
        # Daily means, within the sampling error of the difference.
        for t in 2:(T + 1)
            se = sqrt(var(a[:, t]) / n + var(b[:, t]) / n)
            @test abs(mean(a[:, t]) - mean(b[:, t])) < 4.5 * se
        end
        # Daily variances.
        for t in 3:(T + 1)
            @test var(a[:, t]) ≈ var(b[:, t]) rtol = 0.25
        end
        # Lag-one autocorrelation of daily counts. The estimate for each day
        # is noisy, so days are compared loosely one by one. Their average has
        # far less sampling error and is compared tightly.
        diffs = [cor(a[:, t], a[:, t + 1]) - cor(b[:, t], b[:, t + 1]) for t in 2:T]
        @test all(abs.(diffs) .< 0.1)
        @test abs(mean(diffs)) < 0.03
        # Correlation across days of one infector's offspring.
        if reference === nothing
            @test cor(offspring[1]) ≈ cor(offspring[2]) atol = atol
        else
            @test cor(offspring[1]) ≈ reference atol = 0.03
            @test cor(offspring[2]) ≈ reference atol = 0.03
        end
        @test vec(mean(offspring[1]; dims = 1)) ≈ vec(mean(offspring[2]; dims = 1)) rtol = 0.06
        return cor(offspring[1])
    end

    @testset "agrees with the individual simulation" begin
        weights = [0.3, 0.5, 0.2]
        c = check_agreement(
            BranchingProcess(Poisson(1.3), gt), 8, 3, 1000;
            reference = split_correlation(1.3, 1.3, weights)
        )
        @test all(abs(c[i, j]) < 0.03 for i in 1:3, j in 1:3 if i != j)

        # A negative binomial offspring number is correlated across the days
        # of one infector.
        c = check_agreement(
            BranchingProcess(NegBin(1.3, 0.8), gt), 8, 3, 1000;
            reference = split_correlation(1.3, 1.3 + 1.3^2 / 0.8, weights)
        )
        @test c[1, 2] > 0.25

        R(t) = t < 5 ? 1.6 : 0.8
        renewal = BranchingProcess(
            Infectiousness(RenewalOffspring(R, [0.3, 0.5, 0.2]; k = 1.0))
        )
        c = check_agreement(renewal, 8, 3, 1000)
        @test c[1, 2] > 0.25
    end

    @testset "Poisson mixtures agree with the individual simulation" begin
        # Offspring numbers are correlated across the days of one infector,
        # through a rate that is neither gamma nor constant.
        lognormal = PoissonLognormal(log(1.3) - 0.245, 0.7)
        weibull = PoissonWeibull(1.4, 1.3 / mean(Weibull(1.4, 1.0)))
        for offspring in (lognormal, weibull)
            rule = EpiBranch.count_rule(BranchingProcess(offspring, gt))
            @test mean(rule.ν) ≈ 1 atol = 1.0e-9
            @test rule.R(1) ≈ mean(offspring)
            c = check_agreement(BranchingProcess(offspring, gt), 8, 3, 4000)
            @test c[1, 2] > 0.1
        end
    end

    @testset "other offspring laws agree with the individual simulation" begin
        # Binomial offspring are less variable than Poisson, so the offspring
        # of one infector are negatively correlated across the days.
        weights = [0.3, 0.5, 0.2]
        c = check_agreement(
            BranchingProcess(Binomial(5, 0.3), gt), 8, 3, 1000;
            reference = split_correlation(1.5, 1.05, weights)
        )
        @test c[1, 2] < -0.1
        geometric = Geometric(0.4)
        c = check_agreement(
            BranchingProcess(geometric, gt), 8, 3, 2000;
            reference = split_correlation(mean(geometric), var(geometric), weights)
        )
        @test c[1, 2] > 0.1
    end

    @testset "a generation time off whole time steps runs as individuals" begin
        for g in (Dirac(4.5), DiscreteNonParametric([1.5, 2.5], [0.5, 0.5]))
            model = BranchingProcess(Poisson(1.2), g)
            @test EpiBranch.count_rule(model) === nothing
            s = simulate(model; max_time = 10.0, max_generations = nothing, rng = StableRNG(1))
            @test s isa SimulationState
        end
    end

    @testset "the count route follows whether max_generations was passed, not its value" begin
        model = BranchingProcess(Binomial(5, 0.3), gt)
        route(; kwargs...) = EpiBranch._count_route(
            model, nothing, nothing, nothing, kwargs[:max_generations], 5.0,
            nothing, nothing, StableRNG(1);
            explicit_generations = kwargs[:explicit]
        )
        @test route(; max_generations = 100, explicit = false) === nothing
        @test route(; max_generations = 100, explicit = true) isa EpiBranch.OffspringCountRule
        @test route(; max_generations = nothing, explicit = false) === nothing
    end

    @testset "the members of a cohort keep their own offspring counts" begin
        model = BranchingProcess(Binomial(5, 0.3), gt)
        @test EpiBranch.count_rule(model) isa EpiBranch.OffspringCountRule
        state = count_run(model; max_time = 12, rng = StableRNG(4))
        members = state.cohort_members
        @test all(length(m[1]) == n for (m, n) in zip(members, state.counts))
        people = individuals(state)
        children = zeros(Int, length(people))
        for ind in people
            ind.parent_id > 0 && (children[ind.parent_id] += 1)
        end
        # Once every infection of a cohort has fallen by the last day, each
        # member has had all of its offspring.
        offset = 0
        for d in 0:state.day
            n = state.counts[d + 1]
            if d + length(gt.support) <= state.day
                @test children[(offset + 1):(offset + n)] == Int.(members[d + 1][1])
            end
            offset += n
        end
        @test sum(children) == state.cumulative_cases - state.counts[1]
        # A law with a point mass at zero ends the run.
        dead = count_run(BranchingProcess(Binomial(3, 0.0), gt); max_time = 6, rng = StableRNG(1))
        @test dead.extinct
        @test dead.cumulative_cases == 4
    end

    @testset "the members of a cohort keep their infectiousness" begin
        # With a mixed Poisson law the split of the infections of a cohort
        # among its members depends on the total, so the members are kept.
        model = BranchingProcess(PoissonLognormal(-0.2, 0.9), gt)
        state = count_run(model; max_time = 6, rng = StableRNG(4))
        @test length(state.cohort_members) == state.day + 1
        @test all(
            length(m) == n && sum(m) ≈ total for
                (m, n, total) in zip(
                    first.(state.cohort_members), state.counts, first.(state.cohort_infectiousness)
                )
        )
        @test length(individuals(state)) == state.cumulative_cases
        negbin = count_run(BranchingProcess(NegBin(1.3, 0.8), gt); max_time = 6, rng = StableRNG(4))
        @test all(isempty ∘ only, negbin.cohort_members)
    end

    @testset "the people of a state" begin
        model = BranchingProcess(NegBin(1.5, 0.6), gt)
        state = count_run(model; n_initial = 3, max_time = 14, rng = StableRNG(7))
        @test state isa CountSimulationState
        @test state isa AbstractSimulationState
        @test state.built === nothing
        people = individuals(state)
        @test state.built !== nothing
        @test length(people) == state.cumulative_cases == sum(state.counts)
        @test individuals(state) === people
        @test count(ind -> ind.parent_id == 0, people) == 3
        @test all(ind -> ind.parent_id < ind.id, people)
        @test all(people) do ind
            ind.parent_id == 0 ||
                ind.infection_time - people[ind.parent_id].infection_time in 1:3
        end
        @test all(ind -> ind.generation == (ind.parent_id == 0 ? 0 : people[ind.parent_id].generation + 1), people)
        @test [Int(ind.infection_time) for ind in people] == sort([Int(ind.infection_time) for ind in people])

        # The same seed gives the same line list whenever it is asked for.
        again = count_run(model; n_initial = 3, max_time = 14, rng = StableRNG(7))
        @test isequal(linelist(state), linelist(again))
        @test isequal(linelist(state), linelist(again))
        @test nrow(contacts(state)) == nrow(linelist(state)) - 3
        @test sum(chain_statistics(state).size) == state.cumulative_cases
        @test sum(weekly_incidence(state).cases) == state.cumulative_cases

        # The columns of the individual simulation's line list.
        reference = linelist(individual_run(model; max_time = 14, rng = StableRNG(1)))
        @test names(linelist(state)) == names(reference)
    end

    @testset "natural history and observation are drawn with the line list" begin
        spec = ModelSpec(
            BranchingProcess(Poisson(1.4), gt);
            attributes = clinical_presentation(incubation_period = DiscreteNonParametric(2:6, fill(0.2, 5)))
        )
        state = count_run(spec; max_time = 12, rng = StableRNG(3))
        @test state isa CountSimulationState
        ll = linelist(state)
        @test "date_onset" in names(ll)
        @test "incubation_period" in names(ll)
        @test all(>(0), ll.incubation_period)
        @test names(ll) == names(linelist(individual_run(spec; max_time = 12, rng = StableRNG(3))))
    end

    @testset "continuation of a ModelSpec run" begin
        spec = ModelSpec(
            BranchingProcess(NegBin(1.4, 0.7), gt);
            attributes = clinical_presentation(incubation_period = DiscreteNonParametric(2:6, fill(0.2, 5)))
        )
        straight = count_run(spec; max_time = 20, rng = StableRNG(11))
        state = count_run(spec; max_time = 8, rng = StableRNG(11))
        @test simulate(spec, state; max_time = 20) === state
        @test state.counts == straight.counts
        @test isequal(linelist(state), linelist(straight))
        @test_throws ArgumentError simulate(spec, state; max_time = 5)
        refused = ModelSpec(
            BranchingProcess(NegBin(1.4, 0.7), gt);
            interventions = [Isolation(delay = 2.0, duration = Inf)]
        )
        @test_throws ArgumentError simulate(refused, state; max_time = 25)
    end

    @testset "continuation" begin
        model = BranchingProcess(NegBin(1.4, 0.7), gt)
        straight = count_run(model; max_time = 20, rng = StableRNG(11))
        state = count_run(model; max_time = 8, rng = StableRNG(11))
        individuals(state)
        @test simulate(model, state; max_time = 20) === state
        @test state.built === nothing
        @test state.counts == straight.counts
        @test state.cumulative_cases == straight.cumulative_cases
        @test isequal(linelist(state), linelist(straight))
        @test_throws ArgumentError simulate(model, state; max_time = 5)
        # A different RNG type can take over the continuation.
        other = count_run(model; max_time = 8, rng = StableRNG(11))
        @test simulate(model, other; max_time = 12, rng = Xoshiro(2)) === other
        @test other.rng isa Xoshiro
        @test_throws ArgumentError simulate(
            BranchingProcess(NegBin(1.4, 0.7), Gamma(2.0, 1.0)), state; max_time = 30
        )
    end

    @testset "a continuation follows the reproduction number of the model passed" begin
        g = pdf.(Gamma(4, 1), 1:30)
        g ./= sum(g)
        mk(R; k = 1.0) = BranchingProcess(Infectiousness(RenewalOffspring(R, g; k)))
        start = simulate(
            mk(1.5); n_initial = 20, max_time = 7.0, max_cases = nothing,
            max_generations = nothing, rng = StableRNG(1)
        )
        same = simulate(mk(1.5), copy(start); max_time = 40.0, rng = StableRNG(2))
        zero_R = simulate(mk(0.0), copy(start); max_time = 40.0, rng = StableRNG(2))
        @test zero_R.counts != same.counts
        @test zero_R.cumulative_cases < same.cumulative_cases
        @test all(iszero, zero_R.counts[(end - 10):end])
        @test_throws ArgumentError simulate(mk(1.5; k = 0.5), copy(start); max_time = 40.0)
        @test_throws ArgumentError simulate(
            BranchingProcess(Infectiousness(RenewalOffspring(1.5, g[1:20] ./ sum(g[1:20]); k = 1.0))),
            copy(start); max_time = 40.0
        )
    end

    @testset "a continuation compares offspring rules and campaigns by content" begin
        offspring(p) = BranchingProcess(Binomial(10, p), gt)
        start = simulate(
            offspring(0.2); n_initial = 10, max_time = 5.0, max_cases = nothing,
            max_generations = nothing, rng = StableRNG(1)
        )
        @test simulate(offspring(0.2), copy(start); max_time = 10.0).day == 10
        @test_throws ArgumentError simulate(offspring(0.3), copy(start); max_time = 10.0)
        g = pdf.(Gamma(4, 1), 1:30)
        g ./= sum(g)
        renewal = BranchingProcess(Infectiousness(RenewalOffspring(1.5, g; k = 1.0)))
        @test_throws ArgumentError simulate(renewal, copy(start); max_time = 10.0)

        pop_model = BranchingProcess(Poisson(2.5), gt; population = Population(1000))
        vaccinate(budget) = ModelSpec(
            pop_model;
            interventions = [
                CapacityConstrained(
                    GroupVaccination(leaky_efficacy = 1.0, group_key = :type);
                    budget_per_period = Steps([-0.5, 0.5], [0.0, budget, 0.0]), period = 1.0
                ),
            ]
        )
        vstart = simulate(
            vaccinate(100.0); n_initial = 5, max_time = 3.0, max_cases = nothing,
            max_generations = nothing, rng = StableRNG(1)
        )
        @test simulate(vaccinate(100.0), copy(vstart); max_time = 6.0).day == 6
        @test_throws ArgumentError simulate(vaccinate(200.0), copy(vstart); max_time = 6.0)
        @test_throws ArgumentError simulate(pop_model, copy(vstart); max_time = 6.0)
    end

    @testset "a continuation stops at the run's max_cases" begin
        model = BranchingProcess(Poisson(3.0), gt)
        capped_run(max_time) = simulate(
            model; n_initial = 4, max_time, max_cases = 100, max_generations = nothing,
            rng = StableRNG(3)
        )
        straight = capped_run(20)
        state = capped_run(2)
        @test state.cumulative_cases < 100 <= straight.cumulative_cases
        simulate(model, state; max_time = 20)
        @test state.counts == straight.counts
        @test state.cumulative_cases == straight.cumulative_cases
        # A run that has reached the cap is not continued past it.
        day = straight.day
        simulate(model, straight; max_time = 30)
        @test straight.day == day
    end

    @testset "independent copies" begin
        model = BranchingProcess(PoissonLognormal(-0.2, 0.9), gt)
        for realised in (false, true)
            state = count_run(model; max_time = 4, rng = StableRNG(11))
            realised && individuals(state)
            other = copy(state)
            @test other !== state
            @test isequal(linelist(other), linelist(state))
            @test individuals(other) !== individuals(state)
            expected = deepcopy(state)
            simulate(model, other; max_time = 8)
            simulate(model, expected; max_time = 8)
            @test other.counts == expected.counts
            @test isequal(linelist(other), linelist(expected))
            @test state.day == 4
            @test length(state.counts) == 5
        end

        Random.seed!(1234)
        state = simulate(
            model; n_initial = 4, max_time = 4, max_cases = nothing,
            max_generations = nothing
        )
        other = copy(state)
        simulate(model, other; max_time = 8)
        simulate(model, state; max_time = 8)
        @test other.counts == state.counts
        @test isequal(linelist(other), linelist(state))
    end

    @testset "copying count history" begin
        state = simulate(
            BranchingProcess(
                Poisson(4.5), DiscreteNonParametric([14], [1.0]);
                population = Population(30_000)
            );
            n_initial = 50, max_time = 42.0, max_generations = 10_000,
            rng = Xoshiro(1)
        )
        copy(state)
        deepcopy(state)
        copied_bytes = @allocated copy(state)
        deep_bytes = @allocated deepcopy(state)
        @test copied_bytes < deep_bytes
        other = copy(state)
        other.inflow[1][1] = 123
        other.generation_counts[1][1] = 123
        push!(other.cohort_members[1][1], 123.0)
        @test state.inflow[1][1] != 123
        @test state.generation_counts[1][1] != 123
        @test isempty(state.cohort_members[1][1])
    end

    @testset "a compact state continues as the full state does" begin
        gt14 = DiscreteNonParametric([3, 7, 14], [0.3, 0.4, 0.3])
        for (offspring, population, generations) in (
                (Poisson(1.4), NoPopulation(), nothing),
                (NegBin(1.4, 0.5), Population(4_000), nothing),
                (Binomial(3, 0.5), Population(4_000), nothing),
                (Poisson(1.4), Population(4_000), 4),
            )
            model = BranchingProcess(offspring, gt14; population)
            full = simulate(
                model; n_initial = 20, max_time = 60.0, max_generations = generations,
                max_cases = nothing, rng = Xoshiro(1)
            )
            light = EpiBranch.compact(full)
            @test light.compact
            @test light.first_day == full.day - 13
            @test length(light.generation_counts) == 14
            @test light.counts == full.counts
            simulate(model, full; max_time = 120.0, rng = Xoshiro(2))
            simulate(model, light; max_time = 120.0, rng = Xoshiro(2))
            @test light.counts == full.counts
            @test light.susceptibles == full.susceptibles
            @test light.protected == full.protected
            @test light.cumulative_cases == full.cumulative_cases
            @test light.extinct == full.extinct
            @test light.capped == full.capped
            @test length(light.generation_counts) <= 14
            @test light.first_day == max(0, light.day - 13)
            @test light.generation_counts == full.generation_counts[(light.first_day + 1):end]
            @test isempty(light.inflow)
            @test length(full.inflow) == full.day + 1
        end
        light = EpiBranch.compact(
            simulate(
                BranchingProcess(Poisson(1.4), gt); n_initial = 5, max_time = 10.0,
                max_generations = nothing, max_cases = nothing, rng = Xoshiro(3)
            )
        )
        @test_throws ArgumentError individuals(light)
        @test_throws ArgumentError linelist(light)
        # A copy of a compact state is independent of it.
        other = copy(light)
        other.generation_counts[1][1] = 123
        @test light.generation_counts[1][1] != 123
        @test other.compact && other.first_day == light.first_day
    end

    @testset "extinction" begin
        state = count_run(
            BranchingProcess(Poisson(0.2), gt); n_initial = 1, max_time = 200, rng = StableRNG(2)
        )
        @test state.extinct
        @test state.day < 200
        @test length(individuals(state)) == state.cumulative_cases
        @test is_extinct(state)
    end

    @testset "max_cases ends the run at the end of a day" begin
        model = BranchingProcess(Poisson(2.0), gt)
        state = simulate(
            model; n_initial = 1, max_cases = 50, max_generations = nothing,
            rng = StableRNG(3)
        )
        @test state isa CountSimulationState
        @test state.cumulative_cases >= 50
        @test sum(state.counts[1:(end - 1)]) < 50
        # Continuing runs past the cap.
        simulate(model, state; max_time = state.day + 3)
        @test state.day > 0 && length(state.counts) == state.day + 1
        # A cap met by the index cases ends the run on day 0.
        @test simulate(
            model; n_initial = 60, max_cases = 50, max_generations = nothing,
            rng = StableRNG(3)
        ).day == 0
    end

    @testset "initial cases are checked against the population" begin
        model = BranchingProcess(Poisson(2.0), gt; population = Population(5))
        @test_throws ArgumentError simulate(
            model; n_initial = 10, max_time = 5, max_cases = nothing,
            max_generations = nothing, rng = StableRNG(1)
        )
    end

    @testset "containment_probability on counts" begin
        # The same event as on individuals: extinct with fewer than `max_cases` cases.
        for offspring in (Poisson(1.3), NegativeBinomial(0.5, 0.3))
            model = BranchingProcess(offspring, gt)
            kw = (; max_cases = 60, n_initial = 1)
            on_counts = containment_probability(
                model, 4000; kw..., max_generations = nothing, rng = StableRNG(5)
            )
            on_individuals = containment_probability(
                model, 4000; kw..., stopping_rules = [MaxCases(60), MaxGenerations(1000)],
                rng = StableRNG(6)
            )
            @test abs(on_counts.proportion - on_individuals.proportion) <
                5 * hypot(on_counts.mcse, on_individuals.mcse)
        end
        # A model that qualifies runs on counts and still returns `n` outcomes.
        model = BranchingProcess(Poisson(1.3), gt)
        @test containment_probability(
            model, 50; max_cases = 60, max_generations = nothing, rng = StableRNG(1)
        ).n == 50
        spec = ModelSpec(model)
        @test containment_probability(
            spec, 50; max_cases = 60, max_generations = nothing, rng = StableRNG(1)
        ).n == 50
    end

    @testset "a generation cap" begin
        model = BranchingProcess(NegativeBinomial(0.8, 0.3), gt)
        # The people built from the counts have the generations the counts hold.
        state = simulate(
            model; n_initial = 3, max_time = 30, max_cases = nothing, max_generations = 4,
            rng = StableRNG(1)
        )
        gens = [i.generation for i in individuals(state)]
        @test maximum(gens) <= 4
        padded = [vcat(vec(c), zeros(Int, 5 - length(c))) for c in state.generation_counts]
        @test [count(==(k), gens) for k in 0:4] == sum(padded)
        @test state.counts == sum.(state.generation_counts)
        # A cap beyond what the run can reach costs no more than the days run.
        loose = simulate(
            model; n_initial = 3, max_time = 30, max_cases = nothing,
            max_generations = 10_000_000, rng = StableRNG(1)
        )
        @test maximum(length, loose.generation_counts) <= 31
        @test sum(loose.counts) == loose.cumulative_cases
        # A run that reaches the cap is not extinct; one that dies out first is.
        capped = simulate(
            BranchingProcess(Poisson(4.0), gt); max_time = 40, max_cases = nothing,
            max_generations = 2, rng = StableRNG(2)
        )
        @test !capped.extinct && length(individuals(capped)) == capped.cumulative_cases
        @test simulate(
            BranchingProcess(Poisson(0.1), gt); max_time = 100, max_cases = nothing,
            max_generations = 50, rng = StableRNG(3)
        ).extinct
        alone = simulate(
            BranchingProcess(Poisson(2.0), gt); n_initial = 2, max_cases = nothing,
            max_generations = 3, rng = StableRNG(4)
        )
        @test alone isa CountSimulationState
        @test !alone.extinct && alone.day < 100
        @test maximum(i.generation for i in individuals(alone)) <= 3
        # The same distribution as the individual simulation under the cap.
        for (offspring, G) in ((Poisson(1.4), 3), (NegativeBinomial(0.5, 0.3), 5))
            m = BranchingProcess(offspring, gt)
            on_counts = [
                simulate(
                    m; max_cases = 2000, max_generations = G, rng = StableRNG(i)
                ).cumulative_cases for i in 1:1000
            ]
            on_individuals = [
                simulate(
                    m; max_cases = 2000, stopping_rules = [MaxCases(2000), MaxGenerations(G)],
                    rng = StableRNG(10_000 + i)
                ).cumulative_cases for i in 1:1000
            ]
            @test abs(mean(on_counts) - mean(on_individuals)) <
                5 * hypot(std(on_counts), std(on_individuals)) / sqrt(1000)
            @test abs(mean(on_counts .== 1) - mean(on_individuals .== 1)) < 0.05
        end
        # Containment under a cap agrees with individuals. The default cap is applied.
        m = BranchingProcess(Poisson(1.3), gt)
        kw = (; max_cases = 200, n_initial = 1)
        a = containment_probability(m, 4000; kw..., max_generations = 4, rng = StableRNG(5))
        b = containment_probability(
            m, 4000; kw..., stopping_rules = [MaxCases(200), MaxGenerations(4)], rng = StableRNG(6)
        )
        @test abs(a.proportion - b.proportion) < 5 * hypot(a.mcse, b.mcse)
        @test a.proportion < containment_probability(
            m, 4000; kw..., max_generations = nothing, rng = StableRNG(7)
        ).proportion
        # Continuing keeps the cap.
        state = simulate(
            m; max_time = 3, max_cases = nothing, max_generations = 4, rng = StableRNG(8)
        )
        simulate(m, state; max_time = 12)
        @test maximum(i.generation for i in individuals(state)) <= 4
    end

    @testset "several windows agree with the individual simulation" begin
        gt2 = DiscreteNonParametric(2:4, [0.2, 0.5, 0.3])
        model = BranchingProcess(
            Infectiousness(NegBin(0.8, 0.5); kernel = gt, name = :a),
            Infectiousness(Poisson(0.6); kernel = gt2, name = :b)
        )
        rule = EpiBranch.count_rule(model)
        @test rule isa EpiBranch.CountRules
        @test size(rule.channels) == (2, 1)
        @test count_run(model; max_time = 5, rng = StableRNG(1)) isa CountSimulationState
        # Offspring numbers are correlated across the days of one infector
        # through the first window only.
        c = check_agreement(model, 8, 4, 3000; atol = 0.06)
        @test c[1, 2] > 0.25 && abs(c[1, 4]) < 0.05
        # Windows of different laws do not share infectiousness.
        state = count_run(model; max_time = 6, rng = StableRNG(2))
        @test size(state.cohort_infectiousness[end]) == (2, 1, 1)
        @test length(individuals(state)) == state.cumulative_cases
        @test nrow(linelist(state)) == state.cumulative_cases
        # A window that ends keeps the run on individuals.
        @test EpiBranch.count_rule(
            BranchingProcess(
                Infectiousness(Poisson(0.6); kernel = gt),
                Infectiousness(Poisson(0.6); kernel = gt, until = (:recovered,), name = :b)
            )
        ) === nothing
    end

    @testset "several types agree with the individual simulation" begin
        # Per-type daily counts, padded to `T + 1` days.
        function daily_by_type(state, T)
            counts = zeros(Int, 2, T + 1)
            for ind in individuals(state)
                get(ind.state, :infected, false) || continue
                counts[individual_type(ind), Int(ind.infection_time) + 1] += 1
            end
            return counts
        end
        M = [0.9 0.5; 0.4 0.8]
        T, n = 8, 1500
        for dist_fn in (R -> NegBin(R, 0.8), [NegBin(1.4, 0.5), Poisson(1.2)])
            model = BranchingProcess(M, dist_fn, gt)
            rule = EpiBranch.count_rule(model)
            @test rule isa EpiBranch.CountRules
            @test size(rule.channels) == (1, 2)
            @test rule.allocation[1] ≈ model.infectiousness[1].offspring.alloc_probs
            a = zeros(Int, n, 2, T + 1)
            b = zeros(Int, n, 2, T + 1)
            for i in 1:n
                kw = (; index_types = [1, 2, 2], max_time = T)
                x = simulate(
                    model; kw..., max_cases = nothing, max_generations = nothing,
                    rng = StableRNG(i)
                )
                @test x isa CountSimulationState
                a[i, :, :] = daily_by_type(x, T)
                b[i, :, :] = daily_by_type(
                    simulate(
                        model; kw..., stopping_rules = [MaxTime(Float64(T))],
                        rng = StableRNG(5000 + i)
                    ), T
                )
            end
            for type in 1:2, t in 2:(T + 1)
                se = sqrt(var(a[:, type, t]) / n + var(b[:, type, t]) / n)
                @test abs(mean(a[:, type, t]) - mean(b[:, type, t])) < 4.5 * se
                @test var(a[:, type, t]) ≈ var(b[:, type, t]) rtol = 0.3
            end
            # Counts of the two types are correlated through the shared parents.
            for t in 3:(T + 1)
                @test cor(a[:, 1, t], a[:, 2, t]) ≈ cor(b[:, 1, t], b[:, 2, t]) atol = 0.1
            end
        end
    end

    @testset "the people of a multi-type state have their types" begin
        M = [0.9 0.5; 0.4 0.8]
        model = BranchingProcess(M, R -> NegBin(R, 0.8), gt)
        state = simulate(
            model; index_types = [2, 1, 2], max_time = 10, max_cases = nothing,
            max_generations = nothing, rng = StableRNG(4)
        )
        people = individuals(state)
        @test length(people) == state.cumulative_cases
        @test sum(state.generation_counts[1]; dims = 2) == reshape([1, 2], 2, 1)
        @test individual_type.(people[1:3]) == [1, 2, 2]
        for d in 0:state.day, type in 1:2
            @test count(
                ind -> ind.infection_time == d && individual_type(ind) == type, people
            ) == sum(state.generation_counts[d + 1][type, :])
        end
        @test all(people) do ind
            ind.parent_id == 0 ||
                ind.infection_time - people[ind.parent_id].infection_time in 1:3
        end
        # Types are drawn when none are given, and from a distribution.
        drawn = simulate(
            model; n_initial = 200, max_time = 0, max_cases = nothing,
            max_generations = nothing, rng = StableRNG(1)
        )
        @test 60 < drawn.generation_counts[1][1, 1] < 140
        skewed = simulate(
            model; n_initial = 200, index_types = Categorical([0.9, 0.1]), max_time = 0,
            max_cases = nothing, max_generations = nothing, rng = StableRNG(1)
        )
        @test skewed.generation_counts[1][1, 1] > 150
        # A generation cap counts each type's generations.
        capped = simulate(
            model; index_types = [1, 2], max_time = 30, max_cases = nothing,
            max_generations = 3, rng = StableRNG(2)
        )
        @test maximum(i.generation for i in individuals(capped)) <= 3
        @test capped.counts == [sum(c) for c in capped.generation_counts]
        # A type that infects no one.
        sink = BranchingProcess([0.4 0.0; 0.5 0.0], R -> Poisson(R), gt)
        state = simulate(
            sink; index_types = [1, 1], max_time = 60, max_cases = nothing,
            max_generations = nothing, rng = StableRNG(3)
        )
        @test state isa CountSimulationState
        @test all(
            ind -> individual_type(ind) == 1 ||
                individual_type(individuals(state)[ind.parent_id]) == 1,
            individuals(state)
        )
        @test state.extinct
        # Each of several windows has its own matrix.
        two = BranchingProcess(
            (
                Infectiousness(EpiBranch.MultiTypeOffspring(M, R -> NegBin(R, 0.8)); kernel = gt, name = :a),
                Infectiousness(EpiBranch.MultiTypeOffspring(0.3 .* M, R -> Poisson(R)); kernel = gt, name = :b),
            ); n_types = 2
        )
        @test size(EpiBranch.count_rule(two).channels) == (2, 2)
        # A population with a size for each type stays on counts; a continuous
        # generation time does not.
        @test EpiBranch.count_rule(
            BranchingProcess(M, R -> NegBin(R, 0.8), gt; population = Population([100, 100]))
        ) !== nothing
        @test EpiBranch.count_rule(BranchingProcess(M, R -> NegBin(R, 0.8), Gamma(2.0, 1.0))) === nothing
    end

    @testset "several types and a finite population" begin
        M = [1.2 0.4; 0.3 0.9]
        T = 8
        by_type(state) = begin
            out = zeros(Int, T + 1, 2)
            for ind in individuals(state)
                get(ind.state, :infected, false) || continue
                out[Int(ind.infection_time) + 1, individual_type(ind)] += 1
            end
            out
        end
        # Mean daily cases by type of the count path and the individual
        # simulation, as a z-score of each cell.
        function max_z(model; n = 600, init)
            rng = StableRNG(3)
            counts = [
                by_type(
                    simulate(
                        model; init..., max_time = T, max_cases = nothing,
                        max_generations = nothing, rng
                    )
                ) for _ in 1:n
            ]
            people = [
                by_type(simulate(model; init..., stopping_rules = [MaxTime(Float64(T))], rng))
                    for _ in 1:n
            ]
            m1, m2 = mean(counts), mean(people)
            se = sqrt.((var(counts) .+ var(people)) ./ n) .+ 1.0e-9
            return maximum(abs.((m1 .- m2) ./ se))
        end
        init = (; index_types = [1, 1, 2])
        @test max_z(BranchingProcess(M, R -> NegBin(R, 0.8), gt); init) < 4
        pop = Population([60, 40])
        @test max_z(BranchingProcess(M, R -> Poisson(R), gt; population = pop); init) < 4
        @test max_z(
            BranchingProcess(1.8 .* M, R -> NegBin(R, 0.8), gt; population = Population([80, 50]));
            init
        ) < 4
        @test max_z(
            BranchingProcess(NegBin(2.0, 0.8), gt; population = Population(120));
            init = (; n_initial = 3)
        ) < 4

        # The people of a state have the types and the susceptibles of its counts.
        model = BranchingProcess(1.8 .* M, R -> NegBin(R, 0.8), gt; population = Population([80, 50]))
        state = simulate(
            model; index_types = [1, 1, 2], max_time = 12, max_cases = nothing,
            max_generations = nothing, rng = StableRNG(5)
        )
        @test state isa CountSimulationState
        cases(state) = [
            count(i -> individual_type(i) == j, individuals(state)) for j in 1:2
        ]
        @test cases(state) == [80, 50] .- state.susceptibles
        @test all(state.susceptibles .>= 0)
        @test sum(cases(state)) == state.cumulative_cases
        @test [individual_type(i) for i in individuals(state)[1:3]] == [1, 1, 2]
        @test all(
            i -> individual_type(i) in 1:2 && (i.parent_id == 0 || i.infection_time > individuals(state)[i.parent_id].infection_time),
            individuals(state)
        )
        # A continuation keeps depleting the same susceptibles.
        before = copy(state.susceptibles)
        copied = copy(state)
        simulate(model, state; max_time = 16)
        @test all(state.susceptibles .<= before)
        @test copied.susceptibles == before
        @test cases(state) == [80, 50] .- state.susceptibles

        # A type that infects no one, and a generation cap.
        sink = BranchingProcess([1.5 0.0; 0.8 0.0], R -> Poisson(R), gt)
        state = simulate(
            sink; index_types = [1, 1], max_time = 6, max_cases = nothing,
            max_generations = 3, rng = StableRNG(2)
        )
        @test state isa CountSimulationState
        @test all(i -> individual_type(i) == 1 || i.parent_id != 0, individuals(state))
        @test maximum(i.generation for i in individuals(state)) <= 3
        @test state.counts == sum.(state.generation_counts)
    end

    @testset "vaccination doses reach the susceptibles each day" begin
        model = BranchingProcess(Poisson(2.5), gt; population = Population(1000))
        spec(budget; leaky_efficacy = 1.0, all_or_nothing_efficacy = 1.0, period = 1.0) = ModelSpec(
            model;
            interventions = [
                CapacityConstrained(
                    GroupVaccination(
                        leaky_efficacy = leaky_efficacy, all_or_nothing_efficacy = all_or_nothing_efficacy, group_key = :type
                    );
                    budget_per_period = budget, period = period
                ),
            ]
        )
        run(sp; n = 200, T = 20) = [
            count_run(sp; n_initial = 5, max_time = T, rng = StableRNG(i)) for i in 1:n
        ]
        @test length(EpiBranch.count_rule(spec(10.0)).campaigns) == 1
        # Enough doses on the first day protect everyone who is reached, so
        # nothing spreads beyond the index cases.
        none = run(spec(Steps([-0.5, 0.5], [0.0, 1.0e6, 0.0])))
        @test all(s.cumulative_cases == 5 for s in none)
        # A budget of half the people, spent at once at protection one, removes
        # about half of the susceptibles (995 * 0.5). The epidemic is smaller
        # than without it.
        half = run(spec(Steps([-0.5, 0.5], [0.0, 497.0, 0.0])); n = 100)
        @test mean(only(s.susceptibles) + s.cumulative_cases for s in half) ≈ 1000 - 497 * 995 / 1000 atol = 15
        unvaccinated = run(model; n = 100)
        @test mean(s.cumulative_cases for s in half) < mean(s.cumulative_cases for s in unvaccinated)
        # A dose that protects with probability `leaky_efficacy` removes that share.
        partial = run(spec(Steps([-0.5, 0.5], [0.0, 400.0, 0.0]); leaky_efficacy = 0.5); n = 100)
        @test mean(only(s.susceptibles) + s.cumulative_cases for s in partial) ≈ 1000 - 200 * 0.995 atol = 15
        # `all_or_nothing_efficacy` and `leaky_efficacy` multiply: a dose protects their product
        # of those it reaches, whichever of the two is below one.
        for (r, e) in ((0.5, 1.0), (1.0, 0.5))
            shared = run(
                spec(Steps([-0.5, 0.5], [0.0, 400.0, 0.0]); all_or_nothing_efficacy = r, leaky_efficacy = e);
                n = 100
            )
            @test mean(only(s.susceptibles) + s.cumulative_cases for s in shared) ≈ 1000 - 200 * 0.995 atol = 15
        end
        # A campaign that counts cannot apply runs as individuals.
        @test EpiBranch.count_rule(
            ModelSpec(model; interventions = [GroupVaccination(leaky_efficacy = 1.0, group_key = :type)])
        ) === nothing
        @test EpiBranch.count_rule(
            ModelSpec(BranchingProcess(Poisson(2.5), gt); interventions = spec(10.0).interventions)
        ) === nothing
        # A window that opens after the horizon or closes before the first dose
        # changes nothing: no doses are given and no draws are spent on them.
        windowed(; kw...) = ModelSpec(
            model;
            interventions = [
                Scheduled(
                    CapacityConstrained(
                        GroupVaccination(leaky_efficacy = 1.0, group_key = :type);
                        budget_per_period = 1.0e6, period = 1.0
                    ); kw...
                ),
            ]
        )
        reference = [s.cumulative_cases for s in run(model; n = 30)]
        @test [s.cumulative_cases for s in run(windowed(start_time = 100.0); n = 30)] == reference
        @test [s.cumulative_cases for s in run(windowed(start_time = 0.0, end_time = 0.0); n = 30)] == reference
        # Doses from day 3 stop the spread from then on, so the epidemic is smaller.
        late = run(windowed(start_time = 3.0); n = 30)
        @test mean(s.cumulative_cases for s in late) < mean(reference)
        @test all(i.infection_time < 8 for s in late for i in individuals(s))
        # A per-group budget gives each type its own doses: type 1 is covered
        # and type 2 gets none.
        two = BranchingProcess([2.0 0.0; 0.0 2.0], R -> Poisson(R), gt; population = Population([500, 500]))
        grouped = ModelSpec(
            two;
            interventions = [
                CapacityConstrained(
                    GroupVaccination(leaky_efficacy = 1.0, group_key = :type);
                    budget_per_period = PerGroup(1 => Steps([-0.5, 0.5], [0.0, 1.0e6, 0.0]), 2 => 0.0),
                    period = 1.0
                ),
            ]
        )
        pg = [
            simulate(grouped; index_types = [1, 2], max_time = 15, max_cases = nothing, max_generations = nothing, rng = StableRNG(i))
                for i in 1:30
        ]
        @test all(s.susceptibles[1] == 0 for s in pg)
        @test all(count(i -> individual_type(i) == 1, individuals(s)) == 1 for s in pg)
        @test mean(s.susceptibles[2] for s in pg) < 400
        # A shared budget over several types is split in proportion to
        # population size. It covers half the people, so each type loses about half.
        shared = ModelSpec(
            two;
            interventions = [
                CapacityConstrained(
                    GroupVaccination(leaky_efficacy = 1.0, group_key = :type);
                    budget_per_period = Steps([-0.5, 0.5], [0.0, 500.0, 0.0]), period = 1.0
                ),
            ]
        )
        sh = [
            simulate(shared; index_types = [1, 2], max_time = 1, max_cases = nothing, max_generations = nothing, rng = StableRNG(i))
                for i in 1:60
        ]
        for j in 1:2
            @test mean(s.susceptibles[j] for s in sh) ≈ 499 * 0.5 atol = 15
        end
        # A per-group budget that does not fit the population raises an error.
        @test_throws ArgumentError EpiBranch.count_rule(
            ModelSpec(
                model;
                interventions = [
                    CapacityConstrained(
                        GroupVaccination(leaky_efficacy = 1.0, group_key = :type);
                        budget_per_period = PerGroup(1 => 10.0, 2 => 10.0), period = 1.0
                    ),
                ]
            )
        )
    end

    @testset "counted offspring laws agree with the individual simulation" begin
        M = [1.2 0.4; 0.3 0.9]
        T = 6
        by_type(state) = begin
            out = zeros(Int, T + 1, 2)
            for ind in individuals(state)
                get(ind.state, :infected, false) || continue
                out[Int(ind.infection_time) + 1, individual_type(ind)] += 1
            end
            out
        end
        function max_z(model; n = 300, init)
            rng = StableRNG(3)
            run_counts() = simulate(
                model; init..., max_time = T, max_cases = nothing, max_generations = nothing, rng
            )
            counts = [by_type(run_counts()) for _ in 1:n]
            people = [
                by_type(simulate(model; init..., stopping_rules = [MaxTime(Float64(T))], rng))
                    for _ in 1:n
            ]
            m1, m2 = mean(counts), mean(people)
            se = sqrt.((var(counts) .+ var(people)) ./ n) .+ 1.0e-9
            return maximum(abs.((m1 .- m2) ./ se))
        end
        init = (; index_types = [1, 1, 2])
        @test max_z(BranchingProcess(Binomial(6, 0.25), gt); init = (; n_initial = 3)) < 4
        @test max_z(BranchingProcess(Geometric(0.45), gt); init = (; n_initial = 3)) < 4
        @test max_z(BranchingProcess(1.5 .* M, R -> Binomial(8, R / 8), gt); init) < 4
        @test max_z(BranchingProcess(M, R -> Geometric(1 / (1 + R)), gt); init) < 4
        @test max_z(
            BranchingProcess(Geometric(0.3), gt; population = Population(100));
            init = (; n_initial = 3)
        ) < 4
        @test max_z(
            BranchingProcess(1.5 .* M, R -> Binomial(8, R / 8), gt; population = Population([70, 40]));
            init
        ) < 4
        @test max_z(
            BranchingProcess(1.5 .* M, R -> Geometric(1 / (1 + R)), gt; population = Population([70, 40]));
            init
        ) < 4

        # Each offspring belongs to one member. A person has no more children
        # than their draw, and the susceptibles match the cases.
        model = BranchingProcess(
            1.5 .* M, R -> Binomial(3, R / 3), gt; population = Population([70, 40])
        )
        state = simulate(
            model; index_types = [1, 1, 2], max_time = 10, max_cases = nothing,
            max_generations = nothing, rng = StableRNG(7)
        )
        @test state isa CountSimulationState
        people = individuals(state)
        children = zeros(Int, length(people))
        for ind in people
            ind.parent_id > 0 && (children[ind.parent_id] += 1)
        end
        @test maximum(children) <= 3
        @test length(people) == state.cumulative_cases
        @test [count(i -> individual_type(i) == j, people) for j in 1:2] == [70, 40] .- state.susceptibles
        # A type that infects no one, a generation cap and a continuation.
        sink = BranchingProcess([1.5 0.0; 0.8 0.0], R -> Binomial(4, R / 4), gt)
        state = simulate(
            sink; index_types = [1, 1], max_time = 6, max_cases = nothing,
            max_generations = 3, rng = StableRNG(2)
        )
        @test state isa CountSimulationState
        @test state.counts == sum.(state.generation_counts)
        @test maximum(i.generation for i in individuals(state)) <= 3
        one = BranchingProcess(Geometric(0.4), gt)
        a = simulate(one; n_initial = 5, max_time = 12, max_cases = nothing, max_generations = nothing, rng = StableRNG(9))
        b = simulate(one; n_initial = 5, max_time = 6, max_cases = nothing, max_generations = nothing, rng = StableRNG(9))
        simulate(one, b; max_time = 12)
        @test length(individuals(b)) == b.cumulative_cases
    end

    @testset "which runs take the count-level path" begin
        model = BranchingProcess(Poisson(1.2), gt)
        @test count_run(model; max_time = 5, rng = StableRNG(1)) isa CountSimulationState
        kw = (; max_time = 5, max_cases = nothing, max_generations = nothing, rng = StableRNG(1))
        # A generation limit or a stopping rule needs individuals.
        @test simulate(model; max_time = 5, rng = StableRNG(1)) isa SimulationState
        @test simulate(model; kw..., max_cases = 100) isa CountSimulationState
        @test simulate(model; kw..., max_time = nothing, max_cases = 100) isa CountSimulationState
        @test simulate(model; kw..., max_generations = 4) isa CountSimulationState
        @test simulate(model; kw..., stopping_rules = [MaxTime(5.0)]) isa SimulationState
        @test simulate(model; kw..., condition = 1:1000) isa SimulationState
        @test simulate(model; kw..., rng = CommonRandomNumbers(1)) isa SimulationState
        # A continuous generation time, a function-valued offspring, a window
        # that ends and interventions that counts cannot apply run as individuals.
        @test EpiBranch.count_rule(BranchingProcess(Poisson(1.2), Gamma(2.0, 1.0))) === nothing
        @test EpiBranch.count_rule(BranchingProcess(Poisson(1.2))) === nothing
        @test EpiBranch.count_rule(BranchingProcess(Poisson(1.2), gt; population = Population(1000))) !== nothing
        M = [1.2 0.4; 0.3 0.9]
        two = BranchingProcess(M, R -> NegBin(R, 0.8), gt)
        @test EpiBranch.count_rule(two) isa EpiBranch.CountRules
        @test EpiBranch.count_rule(two).allocation[1] ≈ [0.8 0.4 / 1.3; 0.2 0.9 / 1.3] atol = 1.0e-12
        @test EpiBranch.count_rule(BranchingProcess(M, R -> Poisson(R), gt; population = Population([50, 30]))) !== nothing
        @test EpiBranch.count_rule(BranchingProcess(M, R -> Poisson(R), gt; population = Population(80))) === nothing
        @test EpiBranch.count_rule(BranchingProcess(M, R -> Binomial(5, R / 5), gt)) isa
            EpiBranch.CountRules{<:AbstractMatrix{<:EpiBranch.OffspringCountRule}}
        @test EpiBranch.count_rule(BranchingProcess(M, [Binomial(5, 0.3), NegBin(1.0, 0.5)], gt)) === nothing
        @test simulate(two; kw..., max_time = 5, index_types = [1, 2]) isa CountSimulationState
        @test simulate(two; kw..., max_time = 5, index_types = DiscreteUniform(1, 2)) isa CountSimulationState
        @test EpiBranch.count_rule(BranchingProcess(Binomial(5, 0.3), gt)) isa EpiBranch.OffspringCountRule
        @test EpiBranch.count_rule(BranchingProcess(Geometric(0.4), gt)) isa EpiBranch.OffspringCountRule
        @test EpiBranch.count_rule(BranchingProcess(Binomial(5, 0.3), Gamma(2.0, 1.0))) === nothing
        @test EpiBranch.count_rule(BranchingProcess(DiscreteUniform(-1, 2), gt)) === nothing
        @test EpiBranch.count_rule(BranchingProcess(Poisson(1.2), DiscreteNonParametric(0:2, [0.2, 0.5, 0.3]))) ===
            nothing
        @test EpiBranch.count_rule(
            BranchingProcess(Infectiousness(Poisson(1.2); until = (:recovered,), kernel = gt))
        ) === nothing
        @test EpiBranch.count_rule(
            BranchingProcess(Infectiousness(RenewalOffspring(1.3, Gamma(4.0, 1.0); R_max = 1.3)))
        ) === nothing
        @test EpiBranch.count_rule(ModelSpec(model; interventions = [Isolation(delay = 2.0, duration = Inf)])) === nothing
        @test EpiBranch.count_rule(ModelSpec(model)) !== nothing
        @test EpiBranch.count_rule(model).g ≈ [0.3, 0.5, 0.2]
    end

    @testset "repeated runs and containment" begin
        model = BranchingProcess(NegBin(1.5, 0.5), gt)
        kw = (; n_initial = 2, max_time = 40, max_cases = nothing, max_generations = nothing)
        states = simulate(model, 20; kw..., rng = StableRNG(3))
        @test all(s -> s isa CountSimulationState, states)
        @test length(states) == 20
        again = simulate(model, 20; kw..., rng = StableRNG(3))
        @test [s.counts for s in states] == [s.counts for s in again]
        @test length(unique(s.counts for s in states)) > 1
        @test containment_probability(states).n_contained == count(s -> s.extinct, states)
        # `parallel` gives count states too.
        par = simulate(model, 20; kw..., rng = StableRNG(3), parallel = true)
        @test all(s -> s isa CountSimulationState, par)
        # A qualifying spec also gives count states, for runs and for containment.
        spec = ModelSpec(model)
        spec_states = simulate(spec, 5; kw..., rng = StableRNG(3))
        @test all(s -> s isa CountSimulationState, spec_states)
        @test [s.counts for s in spec_states] == [s.counts for s in states[1:5]]
        @test 0 <= containment_probability(spec, 50; kw..., rng = StableRNG(3)).proportion <= 1
        # A model that is not on the count path still gives individual runs.
        slow = BranchingProcess(NegBin(1.5, 0.5), Gamma(2.0, 1.0))
        @test simulate(slow, 3; kw..., rng = StableRNG(3)) isa Vector{<:SimulationState}

        n = 3000
        # A short horizon keeps the individual runs small for surviving lineages.
        by_counts = containment_probability(
            model, n; kw..., max_time = 15, rng = StableRNG(4)
        )
        by_people = containment_probability(
            model, n; n_initial = 2, stopping_rules = [MaxTime(15.0)], rng = StableRNG(5)
        )
        @test 0.1 < by_counts.proportion < 0.9
        @test abs(by_counts.proportion - by_people.proportion) <
            4 * hypot(by_counts.mcse, by_people.mcse)
    end
end

@testset "count_rule follows the attributes" begin
    model = BranchingProcess(NegBin(2.0, 0.5), DiscreteNonParametric(1:3, [0.3, 0.5, 0.2]))
    spec(attrs) = ModelSpec(model; attributes = attrs)
    @test EpiBranch.count_rule(spec(transmission_traits())) !== nothing
    @test EpiBranch.count_rule(spec(transmission_traits(susceptibility = 0))) === nothing
end

@testset "count_rule needs every delay on whole time steps" begin
    model = BranchingProcess(NegBin(2.0, 0.5), DiscreteNonParametric(1:3, [0.3, 0.5, 0.2]))
    whole = DiscreteNonParametric(2:6, fill(0.2, 5))
    half = DiscreteNonParametric([1.5, 2.5], [0.5, 0.5])
    counts(; kwargs...) = EpiBranch.count_rule(ModelSpec(model; kwargs...)) !== nothing
    @test counts(attributes = clinical_presentation(incubation_period = whole))
    @test counts(attributes = clinical_presentation(incubation_period = 3))
    @test !counts(attributes = clinical_presentation(incubation_period = LogNormal(1.5, 0.4)))
    @test !counts(attributes = clinical_presentation(incubation_period = half))
    @test !counts(attributes = clinical_presentation(incubation_period = 2.5))
    @test counts(progression = [Reporting(delay = Poisson(2.0))])
    @test !counts(progression = [Reporting(delay = Gamma(2.0, 1.5))])
    @test !counts(progression = [Transition(:recovered; rate = 0.2, terminal = true)])
    @test !counts(
        attributes = clinical_presentation(incubation_period = whole),
        progression = [Reporting(delay = whole), Hospitalisation(delay = Gamma(2.0, 1.0))]
    )
    spec = ModelSpec(
        model;
        attributes = clinical_presentation(incubation_period = LogNormal(1.5, 0.4)),
        progression = [Reporting(delay = Gamma(2.0, 1.5))]
    )
    state = simulate(
        spec; n_initial = 5, max_time = 15.0, max_generations = 20, rng = Xoshiro(1)
    )
    @test state isa SimulationState
end

struct _DrawsATime end
(::_DrawsATime)(rng, ind) = (ind.state[:custom_time] = rand(rng); nothing)

struct _HeldElsewhere <: EpiBranch.AbstractClinicalTransition
    wait::Distribution
end
struct _HeldElsewhereCounted <: EpiBranch.AbstractClinicalTransition
    wait::Distribution
end
EpiBranch.whole_step_delays(::_HeldElsewhereCounted) = true

@testset "count_rule asks each component whether its delays are whole time steps" begin
    model = BranchingProcess(NegBin(2.0, 0.5), DiscreteNonParametric(1:3, [0.3, 0.5, 0.2]))
    counts(; kwargs...) = EpiBranch.count_rule(ModelSpec(model; kwargs...)) !== nothing
    @test !counts(attributes = _DrawsATime())
    @test !counts(attributes = [_DrawsATime()])
    # Without a method a step is not read, even where its delay is on whole time steps.
    @test !counts(progression = [_HeldElsewhere(Poisson(2.0))])
    @test !counts(progression = [_HeldElsewhereCounted(Poisson(2.0)), _HeldElsewhere(Poisson(2.0))])
    @test counts(progression = [_HeldElsewhereCounted(Poisson(2.0))])
end

@testset "simulate(model, n) on the count path matches single runs" begin
    model = BranchingProcess(Poisson(2.0), DiscreteUniform(1, 3))
    @test EpiBranch.count_rule(model) !== nothing
    sizes(states) = [length(individuals(s)) for s in states]
    n = 200

    @testset "max_generations" begin
        kw = (; max_generations = 2, max_time = 40, max_cases = nothing)
        singles = sizes([simulate(model; kw..., rng = Xoshiro(i)) for i in 1:n])
        many = sizes(simulate(model, n; kw..., rng = Xoshiro(1)))
        @test abs(mean(singles) - mean(many)) < 1.0
        @test maximum(many) < 100
    end

    @testset "index_types" begin
        typed = BranchingProcess([0.9 0.5; 0.4 0.8], R -> NegBin(R, 0.8), DiscreteUniform(1, 3))
        @test EpiBranch.count_rule(typed) !== nothing
        kw = (; index_types = [2, 1, 2], max_generations = 1, max_time = 40)
        for s in simulate(typed, 20; kw..., rng = Xoshiro(1))
            @test individual_type.(individuals(s)[1:3]) == [1, 2, 2]
        end
    end

    @testset "max_cases and n_initial" begin
        kw = (; n_initial = 3, max_cases = 30, max_generations = nothing, max_time = 40)
        singles = sizes([simulate(model; kw..., rng = Xoshiro(i)) for i in 1:n])
        many = sizes(simulate(model, n; kw..., rng = Xoshiro(1)))
        @test abs(mean(singles) - mean(many)) < 3.0
    end

    @testset "a state flagged extinct at a max_time cut gains no cases when continued" begin
        model = BranchingProcess(
            NegBin(0.9, 0.5), DiscreteNonParametric(1:4, [0.1, 0.4, 0.3, 0.2])
        )
        flagged = 0
        for seed in 1:1000
            s = simulate(
                model; n_initial = 2, max_time = 6, max_generations = nothing,
                rng = Xoshiro(seed)
            )
            s.extinct || continue
            flagged += 1
            before = s.cumulative_cases
            @test simulate(model, s; max_time = 30).cumulative_cases == before
        end
        @test flagged > 0
    end

    @testset "extinction agrees with individuals once the run has ended" begin
        cut_gt = DiscreteNonParametric(1:6, [0.1, 0.2, 0.3, 0.2, 0.1, 0.1])
        runs = 4000
        count_run(model; n_initial, max_time, rng) = simulate(
            model; n_initial, max_time, max_cases = nothing, max_generations = nothing, rng
        )
        individual_run(model; n_initial, max_time, rng) = simulate(
            model; n_initial, stopping_rules = [MaxTime(Float64(max_time))], rng
        )
        for law in (Poisson(1.5), NegBin(1.5, 0.5), Binomial(3, 0.5))
            model = BranchingProcess(law, cut_gt; population = Population(200))
            counts = [
                count_run(model; n_initial = 1, max_time = 200, rng = Xoshiro(i)).extinct
                    for i in 1:runs
            ]
            individuals_ = [
                individual_run(model; n_initial = 1, max_time = 200, rng = Xoshiro(10^6 + i)).extinct
                    for i in 1:runs
            ]
            p_counts, p_individuals = mean(counts), mean(individuals_)
            se = sqrt(p_counts * (1 - p_counts) / runs + p_individuals * (1 - p_individuals) / runs)
            @test abs(p_counts - p_individuals) <= 4 * se
        end
    end
end

@testset "an individual-level run from daily counts" begin
    recovery = Gamma(4, 1)
    model = ModelSpec(
        HomogeneousProcess(; transmission_rate = 0.3, population_size = 20_000);
        progression = [Transition(:recovered; from = :infection, delay = recovery, terminal = true)]
    )
    counts = [20, 30, 40]
    now = 2.0

    @testset "each count becomes that many hosts infected at the start of their day" begin
        state = state_from_cases(model, counts; rng = StableRNG(1))
        infected = filter(ind -> get(ind.state, :infected, false), individuals(state))
        @test length(infected) == sum(counts)
        @test sort([ind.infection_time for ind in infected]) ==
            sort(reduce(vcat, [fill(Float64(d - 1), c) for (d, c) in enumerate(counts)]))
        @test allunique(ind.id for ind in infected)
        @test all(ind -> ind.state[:index], infected)
    end

    @testset "a count-level state hands over its counts" begin
        g = pdf.(Gamma(4, 1), 1:30)
        g ./= sum(g)
        count_state = simulate(
            BranchingProcess(Infectiousness(RenewalOffspring(1.3, g; k = 1.0)));
            n_initial = 10, max_time = 20.0, max_cases = nothing, max_generations = nothing,
            rng = StableRNG(1)
        )
        small = ModelSpec(
            HomogeneousProcess(; transmission_rate = 0.3, population_size = 1000);
            progression = [Transition(:recovered; from = :infection, delay = recovery, terminal = true)]
        )
        state = state_from_cases(small, count_state; rng = StableRNG(3))
        @test state.cumulative_cases == count_state.cumulative_cases
        simulate(small, state; max_time = 30.0)
        @test state.cumulative_cases > count_state.cumulative_cases
        @test_throws ArgumentError state_from_cases(
            HomogeneousProcess(; transmission_rate = 0.3, population_size = 50), count_state
        )
    end

    @testset "the infections after `now` match the infectiousness the hosts have left" begin
        # Hosts infect from their own infection time. The expected number of
        # infections they make in (now, now + h] is β times the infectious time
        # they spend there, with the population large enough to ignore depletion.
        h = 1.0
        times = reduce(vcat, [fill(Float64(d - 1), c) for (d, c) in enumerate(counts)])
        infectious_time = sum(
            sum(ccdf(recovery, s - t) for s in (now + h / 2000):(h / 1000):(now + h)) * h / 1000
                for t in times
        )
        expected = 0.3 * infectious_time
        children = map(1:300) do i
            state = state_from_cases(model, counts; now, rng = StableRNG(i))
            seeds = Set(ind.id for ind in individuals(state) if get(ind.state, :infected, false))
            simulate(model, state; max_time = now + h)
            count(
                ind -> get(ind.state, :infected, false) && ind.parent_id in seeds &&
                    ind.infection_time > now, individuals(state)
            )
        end
        @test abs(mean(children) - expected) < 4 * std(children) / sqrt(length(children))
    end

    @testset "a branching process drops the contacts made before `now`" begin
        R, kernel = 0.8, Gamma(2.5, 2.0)
        bp = BranchingProcess(Poisson(R), kernel)
        counts_bp = [30, 20]
        now_bp = 3.0
        expected = R * (30 * ccdf(kernel, now_bp) + 20 * ccdf(kernel, now_bp - 1))
        later = map(1:300) do i
            state = state_from_cases(bp, counts_bp; now = now_bp, rng = StableRNG(i))
            @test state.cumulative_cases == 50
            simulate(bp, state; max_time = 200.0)
            count(ind -> get(ind.state, :infected, false) && 1 <= ind.parent_id <= 50, individuals(state))
        end
        @test abs(mean(later) - expected) < 4 * std(later) / sqrt(length(later))
    end

    @testset "bad counts are refused" begin
        @test_throws ArgumentError state_from_cases(model, [0, 0])
        @test_throws ArgumentError state_from_cases(model, [3, -1])
        @test_throws ArgumentError state_from_cases(model, [3, 2]; now = 0.0)
        @test_throws ArgumentError state_from_cases(model, [30_000])
    end
end

@testset "Continuing a count-level run with given infections" begin
    gt = DiscreteNonParametric(1:3, [0.3, 0.5, 0.2])
    R = 2.0
    model = BranchingProcess(Poisson(R), gt)
    start(model; kwargs...) = simulate(
        model; n_initial = 6, max_time = 3, max_cases = nothing, max_generations = nothing,
        rng = StableRNG(4), kwargs...
    )

    @testset "the counts are the given ones and the level is the count over the mean" begin
        state = start(model)
        counts = copy(state.counts)
        mean_due(t) = sum(R * gt.p[l] * counts[t - l] for l in 1:3 if t - l >= 1)
        levels = continue_with_infections!(model, state, [30 20])
        @test state.counts == [counts; 30; 20]
        @test state.day == 5
        @test levels[1] ≈ 30 / mean_due(length(counts) + 1)
        # The step counts people infected on the first day as causes of the second.
        counts2 = [counts; 30]
        due2 = sum(R * gt.p[l] * counts2[length(counts2) + 1 - l] for l in 1:3)
        @test levels[2] ≈ 20 / due2
        @test continue_with_infections!(model, state, [10]) isa Vector
        @test state.counts[end] == 10
    end

    @testset "the people built from the state have the given counts" begin
        state = start(model)
        continue_with_infections!(model, state, [25 15])
        people = individuals(state)
        @test length(people) == state.cumulative_cases
        @test count(i -> i.infection_time == 4.0, people) == 25
        @test count(i -> i.infection_time == 5.0, people) == 15
    end

    @testset "the level averages one when the counts are drawn from the model" begin
        levels = map(1:400) do i
            state = simulate(
                model; n_initial = 20, max_time = 3, max_cases = nothing,
                max_generations = nothing, rng = StableRNG(i)
            )
            before = state.counts[end]
            simulate(model, state; max_time = 4)
            twin = simulate(
                model; n_initial = 20, max_time = 3, max_cases = nothing,
                max_generations = nothing, rng = StableRNG(i)
            )
            only(continue_with_infections!(model, twin, [state.counts[end]]))
        end
        @test abs(mean(levels) - 1) < 4 * std(levels) / sqrt(length(levels))
    end

    @testset "types do not affect one another and a finite population is depleted" begin
        M = [1.2 0.4; 0.4 1.2]
        two = BranchingProcess(M, R -> Poisson(R), gt; population = Population([200, 120]))
        state = simulate(
            two; index_types = [1, 1, 2], max_time = 3, max_cases = nothing,
            max_generations = nothing, rng = StableRNG(2)
        )
        before = copy(state.susceptibles)
        levels = continue_with_infections!(two, state, [12 5; 0 9])
        @test state.generation_counts[end - 1] == reshape([12, 0], 2, 1)
        @test state.generation_counts[end] == reshape([5, 9], 2, 1)
        @test state.susceptibles == before .- [17, 9]
        @test levels[2, 1] == 0.0
        @test all(isfinite, levels) && all(>=(0), levels)
        probe = simulate(
            two; index_types = [1, 1, 2], max_time = 3, max_cases = nothing,
            max_generations = nothing, rng = StableRNG(2)
        )
        @test_throws ArgumentError continue_with_infections!(two, copy(probe), [probe.susceptibles[1] + 1, 0])
        @test continue_with_infections!(two, copy(probe), [probe.susceptibles[1], 0])[1] == Inf
        kept = copy(probe)
        @test_throws ArgumentError continue_with_infections!(
            two, probe, [1 0 0; 1 probe.susceptibles[2] + 1 0]
        )
        @test probe.susceptibles == kept.susceptibles
        @test probe.day == kept.day && probe.counts == kept.counts
    end

    @testset "a finite population gives the level that inverts the expected count" begin
        finite = BranchingProcess(Poisson(R), gt; population = Population(300))
        state = start(finite)
        sus, counts = state.susceptibles[1], copy(state.counts)
        potential = sum(R * gt.p[l] * counts[end + 1 - l] for l in 1:3)
        level = only(continue_with_infections!(finite, state, [25]))
        @test level ≈ -300 * log1p(-25 / sus) / potential
        @test state.susceptibles[1] == sus - 25
    end

    @testset "impossible or unsupported inputs are refused" begin
        quiet = BranchingProcess(Poisson(0.0), gt)
        dead = simulate(
            quiet; n_initial = 2, max_time = 8, max_cases = nothing,
            max_generations = nothing, rng = StableRNG(1)
        )
        @test_throws ArgumentError continue_with_infections!(quiet, dead, [3])
        @test_throws DimensionMismatch continue_with_infections!(model, start(model), [1 2; 3 4])
        @test_throws ArgumentError continue_with_infections!(model, start(model), [-1])
        counted = BranchingProcess(Binomial(4, 0.5), gt)
        state = simulate(
            counted; n_initial = 4, max_time = 3, max_cases = nothing,
            max_generations = nothing, rng = StableRNG(1)
        )
        @test state isa CountSimulationState
        @test_throws ArgumentError continue_with_infections!(counted, state, [2])
    end
end

@testset "A count-level run allocates little" begin
    gt = DiscreteNonParametric(1:3, [0.3, 0.5, 0.2])
    model = BranchingProcess(NegBin(1.1, 0.5), gt)
    run(seed) = simulate(
        model; n_initial = 4, max_time = 60, max_cases = nothing,
        max_generations = nothing, rng = Xoshiro(seed)
    )
    batch() = for s in 1:100
        run(s)
    end
    batch()
    @test @allocated(batch()) / 100 < 40_000
end
