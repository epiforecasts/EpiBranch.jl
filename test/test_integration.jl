using DataFrames
using Dates

@testset "Integration" begin
    clinical = CLINICAL

    @testset "threaded runs match one seeded outbreak per index" begin
        model = BranchingProcess(Poisson(0.8), Exponential(5.0))
        sim_opts = EpiBranch._build_sim_opts(
            model, 1, nothing, nothing, 50, nothing, Inf, nothing
        )
        kw = (
            interventions = EpiBranch.interventions(model),
            attributes = EpiBranch.attributes(model),
            progression = EpiBranch.progression(model),
            observation = EpiBranch.observation(model),
            recorder = EpiBranch.recorder(model),
        )
        run(rng) = EpiBranch.simulate_once(model, sim_opts; kw..., rng)
        results = EpiBranch._simulate_n_threaded(
            run, SimulationState, 20, StableRNG(3)
        )
        @test length(results) == 20
        rng = StableRNG(3)
        seeds = [rand(rng, UInt64) for _ in 1:20]
        for i in 1:20
            expected = EpiBranch.simulate_once(
                model, sim_opts; kw..., rng = Random.Xoshiro(seeds[i])
            )
            @test length(results[i].individuals) == length(expected.individuals)
        end
    end

    @testset "simulate(model, n) returns correct count" begin
        rng = StableRNG(42)
        model = BranchingProcess(Poisson(0.8), Exponential(5.0))
        results = simulate(model, 50; rng = rng)
        @test length(results) == 50
    end

    @testset "containment_probability" begin
        rng = StableRNG(42)
        model = BranchingProcess(Poisson(0.8), Exponential(5.0))
        results = simulate(model, 200; rng = rng)
        cp = containment_probability(results).proportion
        @test cp > 0.5
    end

    @testset "containment_probability mcse and posterior" begin
        model = BranchingProcess(NegBin(1.5, 0.3))
        results = simulate(model, 200; max_cases = 500, rng = StableRNG(42))
        est = containment_probability(results; max_cases = 500)
        @test est.n == 200
        @test est.proportion == count(s -> s.extinct && s.cumulative_cases < 500, results) / 200
        @test est.n_contained == round(Int, est.proportion * 200)
        @test est.mcse ≈ sqrt(est.proportion * (1 - est.proportion) / 200)
        @test est.posterior == Beta(est.n_contained + 0.5, 200 - est.n_contained + 0.5)

        est_model = containment_probability(model, 200; max_cases = 500, rng = StableRNG(42))
        @test est_model.n_contained == est.n_contained
        @test est_model.mcse == est.mcse

        # Every run contained: no standard error, but the Beta still has width
        all_in = EpiBranch._binomial_estimate(50, 50)
        @test all_in.mcse == 0.0
        @test all_in.posterior == Beta(50.5, 0.5)
        @test std(all_in.posterior) > 0
        none_in = EpiBranch._binomial_estimate(0, 50)
        @test none_in.mcse == 0.0
        @test none_in.posterior == Beta(0.5, 50.5)
        @test_throws ArgumentError EpiBranch._binomial_estimate(0, 0)
    end

    @testset "containment_difference" begin
        # Independent: the variances of the two proportions add
        ca = [trues(56); falses(14)]
        cb = [trues(48); falses(32)]
        ind = EpiBranch._contained_difference(ca, cb, false)
        @test ind.difference ≈ 0.2
        @test ind.mcse ≈ sqrt(0.8 * 0.2 / 70 + 0.6 * 0.4 / 80)

        # Paired: standard deviation of the per-run differences over sqrt(n)
        base = [trues(60); falses(40)]
        other = copy(base)
        other[1:10] .= false
        pair = EpiBranch._contained_difference(base, other, true)
        unpair = EpiBranch._contained_difference(base, other, false)
        @test pair.difference == unpair.difference ≈ 0.1
        d = Int.(base) .- Int.(other)
        @test pair.mcse ≈ std(d) / sqrt(100)
        @test pair.mcse < unpair.mcse

        model = BranchingProcess(NegBin(1.5, 0.3))
        a = simulate(model, 200; max_cases = 500, rng = CommonRandomNumbers(1))
        b = simulate(model, 200; max_cases = 500, rng = CommonRandomNumbers(1))
        same = containment_difference(a, b; max_cases = 500, paired = true)
        @test same.difference == 0.0
        @test same.mcse == 0.0
        @test same.a == containment_probability(a; max_cases = 500).proportion
        @test same.paired
        @test_throws ArgumentError containment_difference(a, b[1:100]; paired = true)
        # Unequal sizes are fine when independent
        @test containment_difference(a, b[1:100]).paired == false

        # Runs sharing random numbers give the same difference with or without
        # pairing.
        process = BranchingProcess(NegBin(1.5, 0.3), Exponential(5.0))
        attrs = clinical_presentation(incubation_period = LogNormal(1.6, 0.5))
        iso = Isolation(delay = Exponential(2.0), duration = Inf)
        t = simulate(
            ModelSpec(process; attributes = attrs, interventions = [iso]),
            500; max_cases = 500, rng = CommonRandomNumbers(1)
        )
        u = simulate(
            ModelSpec(process; attributes = attrs),
            500; max_cases = 500, rng = CommonRandomNumbers(1)
        )
        pt = containment_difference(t, u; max_cases = 500, paired = true)
        up = containment_difference(t, u; max_cases = 500)
        @test pt.difference == up.difference
        @test isfinite(pt.mcse) && pt.mcse >= 0

        # An isolation delay longer than any run changes nothing, so the runs
        # stay coupled: paired difference and MCSE are 0, unpaired MCSE is not.
        late = Isolation(delay = Exponential(1.0e12), duration = Inf)
        l = simulate(
            ModelSpec(process; attributes = attrs, interventions = [late]),
            500; max_cases = 500, rng = CommonRandomNumbers(1)
        )
        pl = containment_difference(l, u; max_cases = 500, paired = true)
        ul = containment_difference(l, u; max_cases = 500)
        @test pl.difference == 0.0
        @test pl.mcse == 0.0
        @test ul.mcse > 0

        # From two models: the result matches simulating and comparing, and
        # paired runs of one model are identical.
        tm = ModelSpec(process; attributes = attrs, interventions = [iso])
        um = ModelSpec(process; attributes = attrs)
        pm = containment_difference(tm, um, 500; max_cases = 500, paired = true, seed = 1)
        @test pm == containment_difference(t, u; max_cases = 500, paired = true)
        im = containment_difference(tm, um, 200; max_cases = 500, rng = StableRNG(3))
        @test !im.paired
        @test containment_difference(um, um, 200; max_cases = 500, paired = true).mcse == 0.0
        @test_throws ArgumentError containment_difference(
            tm, um, 10; paired = true, rng = StableRNG(1)
        )
    end

    @testset "weekly_incidence" begin
        rng = StableRNG(42)
        model = BranchingProcess(Poisson(2.0), Exponential(5.0))
        state = simulate(model; max_cases = 100, rng = rng)
        df = weekly_incidence(state)
        @test df isa DataFrame
        @test sum(df.cases) == state.cumulative_cases
    end

    @testset "weekly_incidence with no finite times is an empty typed frame" begin
        model = BranchingProcess(Poisson(2.0), Exponential(5.0))
        state = simulate(model; n_initial = 3, rng = StableRNG(1))
        df = weekly_incidence(state; by = TransitionCount(:no_such_time))
        @test names(df) == ["week", "cases"]
        @test nrow(df) == 0
        @test eltype(df.week) == Date
        @test eltype(df.cases) == Int
    end

    @testset "weekly_incidence by=TransitionCount(:reporting) excludes unreported (Inf) cases" begin
        # A Reporting transition with probability < 1 leaves unreported cases
        # with :reporting_time = Inf. Binning by :reporting must skip those
        # rather than throw InexactError on Day(floor(Int, Inf)).
        rng = StableRNG(42)
        model = BranchingProcess(Poisson(2.0), Exponential(5.0))
        rep = Reporting(delay = LogNormal(1.0, 0.3), probability = 0.5)
        state = simulate(
            ModelSpec(model; progression = [rep], attributes = clinical);
            max_cases = 200, rng = rng
        )
        df = weekly_incidence(state; by = TransitionCount(:reporting))
        @test df isa DataFrame
        n_reported = count(ind -> get(ind.state, :reported, false), individuals(state))
        @test sum(df.cases) == n_reported
        @test 0 < n_reported < state.cumulative_cases    # some, not all, reported
    end

    @testset "simulate with condition" begin
        rng = StableRNG(42)
        model = BranchingProcess(Poisson(1.2), Exponential(5.0))
        state = simulate(model; condition = 10:50, rng = rng)
        @test state.cumulative_cases in 10:50
    end

    @testset "simulate with condition throws on impossible range" begin
        rng = StableRNG(42)
        model = BranchingProcess(Poisson(0.1), Exponential(5.0))
        @test_throws ErrorException simulate(
            model; condition = 1000:2000, max_attempts = 100, rng = rng
        )
    end

    @testset "ringbp-style scenario" begin
        rng = StableRNG(314)
        iso = Isolation(delay = LogNormal(1.0, 0.5), duration = Inf)
        ct = ContactTracing(
            probability = 0.5, delay = Exponential(2.0),
            action = Quarantine(duration = Inf)
        )

        results = simulate(
            ModelSpec(
                BranchingProcess(NegBin(2.5, 0.16), LogNormal(1.6, 0.5));
                interventions = [iso, ct], attributes = clinical
            ),
            500; max_cases = 5000, max_generations = 50, rng = rng
        )

        @test containment_probability(results).proportion >= 0.5
    end

    @testset "Full pipeline: simulate → linelist → chain_statistics" begin
        rng = StableRNG(42)
        state = simulate(
            ModelSpec(BranchingProcess(NegBin(1.5, 0.5), LogNormal(1.6, 0.5)); attributes = clinical);
            max_cases = 100, n_initial = 3, rng = rng
        )

        ll = linelist(state; reference_date = Date(2024, 1, 1))
        @test nrow(ll) == state.cumulative_cases

        ct = contacts(state; reference_date = Date(2024, 1, 1))
        @test nrow(ct) > 0

        cs = chain_statistics(state)
        @test nrow(cs) == 3
        @test sum(cs.size) == state.cumulative_cases
    end

    @testset "Leaky isolation allows more transmission" begin
        rng1 = StableRNG(42)
        iso_perfect = Isolation(delay = Exponential(1.0), post_isolation_transmission = 0.0, duration = Inf)
        results_perfect = simulate(
            ModelSpec(
                BranchingProcess(Poisson(3.0), Exponential(5.0));
                interventions = [iso_perfect], attributes = clinical
            ),
            200; max_cases = 200, rng = rng1
        )

        rng2 = StableRNG(42)
        iso_leaky = Isolation(delay = Exponential(1.0), post_isolation_transmission = 0.5, duration = Inf)
        results_leaky = simulate(
            ModelSpec(
                BranchingProcess(Poisson(3.0), Exponential(5.0));
                interventions = [iso_leaky], attributes = clinical
            ),
            200; max_cases = 200, rng = rng2
        )

        @test containment_probability(results_perfect).proportion >=
            containment_probability(results_leaky).proportion
    end

    @testset "incubation_linked_generation_time convenience" begin
        gt_fn = incubation_linked_generation_time(presymptomatic_fraction = 0.3)
        @test gt_fn isa Function

        rng = StableRNG(42)
        state = simulate(
            ModelSpec(BranchingProcess(NegBin(2.5, 0.16), gt_fn); attributes = clinical);
            max_cases = 50, rng = rng
        )
        @test state.cumulative_cases > 0
    end

    @testset "incubation_linked_generation_time centres asymptomatic cases on their own incubation period" begin
        gt_fn = incubation_linked_generation_time(presymptomatic_fraction = 0.1)
        spec = ModelSpec(
            BranchingProcess(Poisson(1.5), gt_fn);
            attributes = clinical_presentation(
                incubation_period = LogNormal(log(11.0), 0.4), prob_asymptomatic = 0.5
            )
        )
        gs = Float64[]
        ga = Float64[]
        states = simulate(spec, 1500; max_generations = 2, max_cases = nothing, rng = StableRNG(1))
        for s in states, ind in individuals(s)
            (is_infected(ind) && ind.parent_id != 0) || continue
            p = individuals(s)[ind.parent_id]
            push!(is_asymptomatic(p) ? ga : gs, ind.infection_time - p.infection_time)
        end
        @test isapprox(mean(ga), mean(gs); rtol = 0.1)

        asymp = [
            i for s in states for i in individuals(s) if is_infected(i) && is_asymptomatic(i)
        ]
        @test all(i -> isnan(i.state[:onset_time]), asymp)
        @test all(i -> i.state[:incubation_period] > 0, asymp)
        bare = Individual(id = 1, infection_time = 0.0)
        @test_throws ArgumentError gt_fn(bare)
    end

    @testset "incubation_linked_generation_time realises the presymptomatic fraction" begin
        presymp = 0.3
        gt_fn = incubation_linked_generation_time(presymptomatic_fraction = presymp)
        # Incubation period ξ = 5 (≫ ω, so truncation barely perturbs the split).
        ind = Individual(
            id = 1, infection_time = 0.0,
            state = Dict{Symbol, Any}(:onset_time => 5.0)
        )
        d = gt_fn(ind)

        # Realised fraction of generation times shorter than ξ ≈ presymptomatic.
        rng = StableRNG(1)
        draws = [rand(rng, d) for _ in 1:20_000]
        @test isapprox(count(<(5.0), draws) / length(draws), presymp; atol = 0.02)

        # logpdf is normalised over [0, ∞): the density integrates to ≈ 1
        # (before the truncation constant it did not).
        xs = range(0.0, 20.0; length = 4001)
        dens = [exp(logpdf(d, x)) for x in xs]
        integral = sum((dens[i] + dens[i + 1]) / 2 * step(xs) for i in 1:(length(xs) - 1))
        @test isapprox(integral, 1.0; atol = 1.0e-3)
    end

    @testset "incubation_linked_generation_time keeps the presymptomatic share for short incubation periods" begin
        for presymp in (0.15, 0.3, 0.6), rel in (0.2, 0.5, 1.0), inc in (1.0, 2.0, 5.0, 8.0)
            gt_fn = incubation_linked_generation_time(
                presymptomatic_fraction = presymp, relative_spread = rel
            )
            ind = Individual(
                id = 1, infection_time = 0.0,
                state = Dict{Symbol, Any}(:onset_time => inc)
            )
            d = gt_fn(ind)
            @test d.inner.ω ≈ rel * inc
            @test isapprox(cdf(d, inc), presymp; atol = 1.0e-4)
        end
        @test_throws ArgumentError incubation_linked_generation_time(relative_spread = 0.0)
    end

    @testset "_TruncatedSkewNormal has the full univariate law interface" begin
        d = EpiBranch._TruncatedSkewNormal(5.0, 2.0, 1.5)
        @test minimum(d) == 0.0
        @test maximum(d) == Inf
        @test cdf(d, 0.0) == 0.0
        @test cdf(d, -1.0) == 0.0
        @test isapprox(cdf(d, Inf), 1.0)
        @test isapprox(logccdf(d, 0.0), 0.0)

        # cdf is monotone and quantile inverts it, over a range spanning
        # most of the mass as well as the far tail.
        xs = (0.1, 1.0, 3.0, 5.0, 10.0, 50.0)
        ps = cdf.(d, xs)
        @test issorted(ps)
        for (x, p) in zip(xs, ps)
            0.0 < p < 1.0 && @test isapprox(quantile(d, p), x; atol = 1.0e-4)
        end
    end

    @testset "_TruncatedSkewNormal cdf stays monotone for a narrow omega" begin
        # omega much smaller than x - xi narrows the inner density's peak
        # enough that quadgk's adaptive refinement can step clean over it
        # without a breakpoint at xi.
        d = EpiBranch._TruncatedSkewNormal(5.0, 0.05, 1.5)
        xs = 0.0:1.0:100.0
        @test issorted(cdf.(d, xs))
    end

    @testset "_TruncatedSkewNormal normalises correctly for a narrower omega" begin
        # A narrower omega relative to xi than the previous test, matching a
        # tight generation-time/incubation coupling: without a breakpoint at
        # xi in the retained-mass integral too, this reduces the retained
        # mass to zero, and every probability built on it is then wrong.
        d = EpiBranch._TruncatedSkewNormal(10.0, 0.09, 1.5)
        @test isapprox(quantile(d, 0.5), 10.0; atol = 1.0)
        @test isfinite(logpdf(d, 10.0))
    end

    @testset "incubation_linked_generation_time under a calendar" begin
        # A calendar scales the window's kernel, which reads the kernel's
        # `cdf` through `cumhazard`: the gap `_TruncatedSkewNormal` was
        # missing it for.
        model = ModelSpec(
            BranchingProcess(
                Infectiousness(
                    NegBin(3.0, 0.5);
                    kernel = incubation_linked_generation_time(),
                    calendar = Steps([30.0], [1.0, 0.5])
                )
            );
            attributes = clinical
        )
        state = simulate(model, 50; max_cases = 50, rng = StableRNG(1))
        @test length(state) == 50
    end

    @testset "incubation_linked_generation_time in the offspring form" begin
        # The offspring form truncates the kernel at each case's own
        # recovery, which needs `truncated`, in turn needing `cdf`.
        timing = transmission_timing(
            incubation_linked_generation_time();
            offspring = NegBin(1.5, 0.5), infectious_period = Gamma(5.0, 1.0)
        )
        model = ModelSpec(
            BranchingProcess(timing.window);
            progression = timing.progression, attributes = clinical
        )
        state = simulate(model, 50; max_cases = 50, rng = StableRNG(1))
        @test length(state) == 50
    end

    @testset "generation_R output" begin
        rng = StableRNG(42)
        model = BranchingProcess(Poisson(3.0), Exponential(5.0))
        state = simulate(model; condition = 20:500, max_cases = 500, rng = rng)

        df = generation_R(state)
        @test df isa DataFrame
        @test nrow(df) > 0
        @test df.offspring_ratio[1] > 0
    end

    @testset "containment_probability with max_cases" begin
        rng = StableRNG(42)
        model = BranchingProcess(Poisson(2.0), Exponential(5.0))
        results = simulate(model, 100; max_cases = 50, rng = rng)

        cp_naive = containment_probability(results).proportion
        cp_aware = containment_probability(results; max_cases = 50).proportion
        @test cp_aware <= cp_naive
    end

    @testset "containment_probability from a model" begin
        model = BranchingProcess(Poisson(1.5), Exponential(5.0))
        states = simulate(model, 200; max_cases = 50, rng = StableRNG(7))
        @test containment_probability(model, 200; max_cases = 50, rng = StableRNG(7)) ==
            containment_probability(states; max_cases = 50)

        spec = ModelSpec(
            model; interventions = [Isolation(delay = 1.0, duration = Inf)],
            attributes = clinical_presentation(incubation_period = Exponential(5.0))
        )
        states = simulate(spec, 200; max_time = 40.0, rng = StableRNG(7))
        @test containment_probability(spec, 200; max_time = 40.0, rng = StableRNG(7)) ==
            containment_probability(states)

        p = containment_probability(
            model, 200; max_cases = 50, rng = StableRNG(7),
            parallel = true
        )
        @test 0.0 <= p.proportion <= 1.0
        @test_throws MethodError containment_probability(model, 10; condition = 1:5)
        @test_throws MethodError containment_probability(
            model, 10; max_cases = 60, condition = 5:100
        )
    end

    @testset "max_time terminates simulation" begin
        rng = StableRNG(42)
        model = BranchingProcess(Poisson(2.0), Exponential(5.0))
        state = simulate(model; max_cases = 10_000, max_time = 30.0, rng = rng)

        # Check infected individuals only — non-infected contacts may have
        # later generation times but were never active
        infected = filter(is_infected, individuals(state))
        max_inf_time = maximum(ind.infection_time for ind in infected)
        @test max_inf_time <= 40.0  # allow overshoot from last generation
    end

    @testset "Analytical vs simulation extinction" begin
        R, k = 1.5, 0.5
        q_analytical = extinction_probability(R, k)

        rng = StableRNG(42)
        model = BranchingProcess(NegBin(R, k), Exponential(5.0))
        results = simulate(model, 500; max_cases = 5000, max_generations = 200, rng = rng)
        q_simulated = containment_probability(results).proportion

        @test abs(q_analytical - q_simulated) < 0.1
    end

    @testset "is_extinct classification" begin
        # No kwargs mirrors state.extinct.
        ext = simulate(BranchingProcess(Poisson(0.4), Exponential(5.0)); rng = StableRNG(3))
        @test is_extinct(ext) == ext.extinct

        # A capped run is not extinct under a matching max_cases.
        capped = simulate(
            BranchingProcess(Poisson(3.0), Exponential(5.0));
            max_cases = 30, rng = StableRNG(5)
        )
        @test !is_extinct(capped; max_cases = 30)

        # by_week bins on onset (with infection fallback) in 7-day blocks from 0.
        m = BranchingProcess(Poisson(1.0), Exponential(5.0))
        st = EpiBranch.new_state(
            m, EpiBranch.AbstractClinicalTransition[],
            NoAttributes(), StableRNG(1)
        )
        push!(
            individuals(st),
            Individual(
                id = 1,
                state = Dict{Symbol, Any}(:infected => true, :onset_time => 6.9)
            )
        )  # week 1
        push!(
            individuals(st),
            Individual(
                id = 2,
                state = Dict{Symbol, Any}(:infected => true, :onset_time => 7.0)
            )
        )  # week 2
        push!(
            individuals(st),
            Individual(
                id = 3, infection_time = 14.0,
                state = Dict{Symbol, Any}(:infected => true)
            )
        )                      # week 3, fallback
        @test !is_extinct(st; by_week = 1)      # onset 6.9 lands in week 1
        @test !is_extinct(st; by_week = 2)      # onset 7.0 lands in week 2
        @test !is_extinct(st; by_week = 3)      # infection-time fallback lands in week 3
        @test is_extinct(st; by_week = 4)       # nothing in week 4
        @test !is_extinct(st; by_week = 1:2)
    end

    @testset "scenario_sweep" begin
        params = Dict(
            :offspring => [Poisson(0.8), Poisson(1.2)],
            :generation_time => [Exponential(5.0)]
        )
        res = scenario_sweep(params; n_runs = 50, max_cases = 100, rng = StableRNG(1))
        @test res isa DataFrame
        @test nrow(res) == 2                                   # one row per combination
        @test all(0.0 .<= res.containment_probability .<= 1.0)

        # Reproducible with a fresh RNG of the same seed.
        res2 = scenario_sweep(params; n_runs = 50, max_cases = 100, rng = StableRNG(1))
        @test res.containment_probability == res2.containment_probability

        # An unrecognised key (a simulation control, not a sweep axis) is rejected
        # rather than silently producing a column that does not affect the run.
        @test_throws ArgumentError scenario_sweep(
            Dict(:offspring => [Poisson(0.8)], :max_cases => [50, 100]);
            n_runs = 10, rng = StableRNG(1)
        )
    end

    @testset "one spelling for runs and no case cap" begin
        params = Dict(:offspring => [Poisson(0.8)], :generation_time => [Exponential(5.0)])
        res = scenario_sweep(params; n_runs = 30, max_cases = 100, rng = StableRNG(1))
        @test_deprecated scenario_sweep(params; n_sim = 30, max_cases = 100, rng = StableRNG(1))
        old = scenario_sweep(params; n_sim = 30, max_cases = 100, rng = StableRNG(1))
        @test old.containment_probability == res.containment_probability

        m = BranchingProcess(Poisson(0.8), Gamma(2.0, 2.0))
        states = simulate(m, 50; rng = StableRNG(1), max_cases = nothing)
        for cap in (nothing, NoCases())
            @test containment_probability(states; max_cases = cap) ==
                containment_probability(states)
            @test containment_probability(m, 20; max_cases = cap, rng = StableRNG(2)) ==
                containment_probability(m, 20; rng = StableRNG(2), max_cases = nothing)
            @test containment_difference(states, states; max_cases = cap).difference == 0
            @test is_extinct(states[1]; max_cases = cap) == states[1].extinct
        end
        @test length(simulate(m, 5; rng = StableRNG(1), max_cases = NoCases())) == 5
        a = simulate(m; rng = StableRNG(3), max_cases = NoCases())
        b = simulate(m; rng = StableRNG(3), max_cases = nothing)
        @test a.cumulative_cases == b.cumulative_cases
        spec = ModelSpec(m)
        @test length(simulate(spec, 5; rng = StableRNG(1), max_cases = NoCases())) == 5
        @test SimOpts(max_cases = NoCases()).stopping_rules ==
            SimOpts(max_cases = nothing).stopping_rules
        data = ChainSizes([1, 2, 3])
        @test loglikelihood(data, spec; max_cases = NoCases()) ==
            loglikelihood(data, spec; max_cases = nothing)
    end

    @testset "scenario_sweep over rows" begin
        rows = [(; r = 0.5, delay = 1.0), (; r = 3.0, delay = 4.0)]
        build = row -> ModelSpec(
            BranchingProcess(Poisson(row.r), Exponential(5.0));
            progression = [Recovery(delay = Exponential(row.delay))],
            attributes = clinical_presentation(incubation_period = LogNormal(1.6, 0.5))
        )
        res = scenario_sweep(build, rows; n_runs = 50, max_cases = 100, rng = StableRNG(1))
        @test res isa DataFrame
        @test nrow(res) == 2
        @test names(res) == ["r", "delay", "containment_probability"]
        @test res.containment_probability[1] > res.containment_probability[2]

        # A summary of the states, over a DataFrame of draws, with a bare process.
        draws = DataFrame(r = [0.5, 0.8])
        res = scenario_sweep(
            row -> BranchingProcess(Poisson(row.r)), eachrow(draws);
            summary = states -> maximum(s.cumulative_cases for s in states),
            n_runs = 20, max_cases = 100, rng = StableRNG(2)
        )
        @test names(res) == ["r", "summary"]

        # A generator function gives each row the same random numbers.
        same = scenario_sweep(
            _ -> BranchingProcess(Poisson(0.8)), [(; i = 1), (; i = 2)];
            n_runs = 30, max_cases = 100, rng = () -> CommonRandomNumbers(5)
        )
        @test same.containment_probability[1] == same.containment_probability[2]
    end

    @testset "susceptible_fraction dispatches" begin
        # NoPopulation → always 1.0.
        m0 = BranchingProcess(Poisson(1.0), Exponential(5.0))
        s0 = EpiBranch.new_state(
            m0, EpiBranch.AbstractClinicalTransition[],
            NoAttributes(), StableRNG(1)
        )
        @test susceptible_fraction(s0) == 1.0
        @test susceptible_fraction(s0, 1000) == 1.0     # unbounded ignores extra_infected

        # Int population → global depletion, hitting zero at full attack.
        mN = BranchingProcess(Poisson(1.0), Exponential(5.0); population_size = 100)
        sN = EpiBranch.new_state(
            mN, EpiBranch.AbstractClinicalTransition[],
            NoAttributes(), StableRNG(1)
        )
        @test susceptible_fraction(sN) == 1.0
        sN.cumulative_cases = 40
        @test susceptible_fraction(sN) ≈ 0.6
        @test susceptible_fraction(sN, 60) == 0.0       # extra_infected drives it to 0
        sN.cumulative_cases = 100
        @test susceptible_fraction(sN) == 0.0
    end
end

@testset "weekly_incidence and summarise over several outbreaks" begin
    model = ModelSpec(
        BranchingProcess(NegBin(1.0, 0.5), Exponential(5.0));
        attributes = clinical_presentation(incubation_period = LogNormal(1.6, 0.5))
    )
    states = simulate(model, 40; rng = StableRNG(1), max_time = 60.0)
    df = weekly_incidence(states)
    @test names(df) == ["sim_id", "week", "cases"]
    n_weeks = length(unique(df.week))
    @test all(g -> nrow(g) == n_weeks, groupby(df, :sim_id))
    @test sort(unique(df.sim_id)) == 1:40
    @test any(==(0), df.cases)
    @test sum(df.cases) == sum(sum(weekly_incidence(s).cases) for s in states)

    s = summarise(df)
    @test nrow(s) == n_weeks
    @test all(s.n_sim .== 40)
    @test all(s.q2_5 .<= s.q50 .<= s.q97_5)
    # Zero-filled weeks pull the median down relative to non-empty weeks only.
    sparse = filter(:cases => >(0), df)
    @test sum(summarise(sparse).q50) >= sum(s.q50)

    sizes = summarise(chain_statistics(states); value = :size, by = Symbol[], probs = [0.5])
    @test nrow(sizes) == 1
    @test names(sizes) == ["n_sim", "q50"]
    @test_throws ArgumentError summarise(df; probs = [1.5])
end
