# A no-op intervention that draws one extra random number straight from
# `state.rng`, for one individual only, the way an intervention with no effect
# on the outbreak still would. It does not route the draw through `stream`, so
# it stands in for any per-person draw a model or intervention has not yet
# migrated to `stream`.
struct _NoiseForOne <: EpiBranch.AbstractIntervention
    id::Int
end
function EpiBranch.initialise_individual!(n::_NoiseForOne, individual, state)
    individual.id == n.id && rand(state.rng)
    return nothing
end

# Blocks a transmission with a probability drawn anew for each pair.
struct _DrawnRisk <: EpiBranch.AbstractIntervention end
function EpiBranch.competing_risk(::_DrawnRisk, parent, contact, state)
    return Risk(block_probability = Beta(2.0, 2.0))
end

# Block a transmission after a drawn time, or until one.
struct _DrawnEventRisk <: EpiBranch.AbstractIntervention end
function EpiBranch.competing_risk(::_DrawnEventRisk, parent, contact, state)
    return Risk(event_time = Uniform(0.0, 40.0), block_probability = 1.0)
end
struct _DrawnReleaseRisk <: EpiBranch.AbstractIntervention end
function EpiBranch.competing_risk(::_DrawnReleaseRisk, parent, contact, state)
    return Risk(
        event_time = -Inf, release_time = Uniform(0.0, 40.0), block_probability = 1.0
    )
end

# The same risk under two type names.
struct _FixedRiskA <: EpiBranch.AbstractIntervention end
struct _FixedRiskB <: EpiBranch.AbstractIntervention end
function EpiBranch.competing_risk(
        ::Union{_FixedRiskA, _FixedRiskB}, parent, contact, state
    )
    return Risk(block_probability = 0.3)
end

@testset "stream and CommonRandomNumbers" begin
    @testset "stream defaults to the rng itself" begin
        rng = Xoshiro(1)
        @test EpiBranch.stream(rng, 1, :delay) === rng
        @test EpiBranch.stream(rng, (1, 2), :contact) === rng

        srng = StableRNG(1)
        @test EpiBranch.stream(srng, 1, :delay) === srng
    end

    @testset "CommonRandomNumbers keeps one generator per (id, purpose)" begin
        c = CommonRandomNumbers(7)
        s1 = EpiBranch.stream(c, 1, :delay)
        s1_again = EpiBranch.stream(c, 1, :delay)
        @test s1 === s1_again             # same key, same generator object

        s2 = EpiBranch.stream(c, 2, :delay)
        s3 = EpiBranch.stream(c, 1, :acceptance)
        @test s1 !== s2
        @test s1 !== s3

        # Two independently-built `CommonRandomNumbers` with the same seed draw
        # the same value for the same key.
        c2 = CommonRandomNumbers(7)
        @test rand(EpiBranch.stream(c, 1, :delay)) != rand(EpiBranch.stream(c, 1, :delay))
        @test rand(EpiBranch.stream(c2, 5, :contact)) ==
            rand(EpiBranch.stream(CommonRandomNumbers(7), 5, :contact))
    end

    @testset "a person's key has one type with or without an infector" begin
        # A key of two possible types makes every lookup dispatch at run time,
        # which slowed a run on CommonRandomNumbers to twice a plain one.
        c = CommonRandomNumbers(7)
        EpiBranch.register_lineage!(c, 2, 1, 1)
        @test (@inferred EpiBranch._stream_key(c, 1)) isa UInt64
        @test (@inferred EpiBranch._stream_key(c, 2)) isa UInt64
    end

    @testset "a draw not routed through stream behaves like an ordinary rng" begin
        c = CommonRandomNumbers(3)
        c2 = CommonRandomNumbers(3)
        @test [rand(c) for _ in 1:5] == [rand(c2) for _ in 1:5]
        @test rand(c, 1:100) isa Int
        @test rand(c, Exponential(2.0)) isa Float64
        @test randexp(c) isa Float64
        @test randperm(c, 10) isa Vector{Int}
    end

    @testset "an intervention's own draw no longer shifts another person's" begin
        prog = [
            Transition(:onset; from = :infection, delay = Exponential(2.0)),
            Transition(:recovered; from = :infection, delay = 6.0, terminal = true),
        ]
        spec(ivs) = ModelSpec(
            BranchingProcess(Poisson(0.0)); progression = prog, interventions = ivs
        )
        run_sim(ivs, rng) = simulate(spec(ivs); n_initial = 5, rng = rng).individuals

        # Under a plain rng, the noise drawn for individual 1 shifts every
        # later individual's onset draw: none of them agree with the baseline.
        baseline = run_sim(AbstractIntervention[], Xoshiro(42))
        noisy = run_sim([_NoiseForOne(1)], Xoshiro(42))
        @test all(onset_time(baseline[i]) != onset_time(noisy[i]) for i in 2:5)

        # Under `CommonRandomNumbers`, every individual's own onset draw comes
        # from its own stream, so the unrelated noise changes nothing.
        baseline_crn = run_sim(AbstractIntervention[], CommonRandomNumbers(42))
        noisy_crn = run_sim([_NoiseForOne(1)], CommonRandomNumbers(42))
        @test all(onset_time(baseline_crn[i]) == onset_time(noisy_crn[i]) for i in 1:5)
    end

    @testset "a mass-action case's contacts come from its own stream, in time order" begin
        function mass_action_run(isolation_delay, rng)
            spec = ModelSpec(
                HomogeneousProcess(transmission_rate = 0.6, population_size = 200);
                attributes = clinical_presentation(incubation_period = Gamma(2.0, 1.5)),
                interventions = [Isolation(delay = isolation_delay, duration = Inf)]
            )
            return simulate(spec; n_initial = 3, max_time = 40.0, rng).individuals
        end
        infections(people, before = Inf) = sort!(
            [
                (p.id, p.parent_id, p.infection_time) for p in people
                    if is_infected(p) && p.infection_time <= before
            ]
        )

        shared = 0
        for seed in 1:10
            # Later isolation changes nothing before the first isolation of
            # the earlier scenario: a longer window keeps the shorter one's
            # contacts and adds to them.
            baseline = mass_action_run(2.0, CommonRandomNumbers(seed))
            later = mass_action_run(5.0, CommonRandomNumbers(seed))
            first_isolation = minimum(
                get(p.state, :_isolation_start, Inf) for p in baseline
            )
            @test infections(baseline, first_isolation) == infections(later, first_isolation)
            shared += length(infections(baseline, first_isolation))
        end
        # More than the three seeded cases per run were compared.
        @test shared > 30
    end

    @testset "an unkept stream starts where a kept one does and stores nothing" begin
        c = CommonRandomNumbers(4)
        fresh = EpiBranch.unkept_stream(c, (1, 2), :x)
        @test isempty(c.substreams)
        @test rand(fresh, 3) == rand(EpiBranch.stream(c, (1, 2), :x), 3)
        r = Xoshiro(1)
        @test EpiBranch.unkept_stream(r, 1, :x) === r
    end

    @testset "only a window that never closes keeps its mass-action stream" begin
        kept(state, id) = haskey(
            state.rng.substreams,
            hash((state.rng.seed, EpiBranch._stream_key(state.rng, id), (:mass_action, 1)))
        )
        process = HomogeneousProcess(transmission_rate = 0.6, population_size = 100)
        attributes = clinical_presentation(incubation_period = Gamma(2.0, 1.5))
        open_window = simulate(
            ModelSpec(process; attributes); n_initial = 3, max_time = 5.0,
            rng = CommonRandomNumbers(2)
        )
        parents = unique(p.parent_id for p in open_window.individuals if is_infected(p) && p.parent_id > 0)
        @test !isempty(parents) && all(kept(open_window, id) for id in parents)
        spec = ModelSpec(
            process;
            attributes = clinical_presentation(incubation_period = Gamma(2.0, 1.5)),
            interventions = [Isolation(delay = 2.0, duration = Inf)]
        )
        closing = simulate(spec; n_initial = 3, max_time = 40.0, rng = CommonRandomNumbers(2))
        @test count(is_infected, closing.individuals) > 3
        @test !any(kept(closing, p.id) for p in closing.individuals if is_infected(p))
        # A window that closes after the time limit can be redrawn on resume.
        # It keeps its stream.
        paused = simulate(spec; n_initial = 3, max_time = 3.0, rng = CommonRandomNumbers(2))
        @test any(kept(paused, p.id) for p in paused.individuals if is_infected(p))
    end

    @testset "a case that can be reinfected keeps its mass-action stream across episodes" begin
        spec = ModelSpec(
            HomogeneousProcess(; transmission_rate = 5.0, population_size = 30);
            progression = [
                Transition(:recovered; from = :infection, delay = 1.0),
                Transition(:susceptible_again; from = :recovered, delay = 0.5),
            ]
        )
        state = simulate(spec; n_initial = 1, max_time = 50.0, rng = CommonRandomNumbers(1))
        @test any(ind -> !isempty(ind.episodes), individuals(state))
        # Every window closes within the limit, yet the second episode of a case
        # continues the stored stream of the first.
        reinfected = [p for p in individuals(state) if !isempty(p.episodes)]
        @test all(
            p -> haskey(
                state.rng.substreams,
                hash((state.rng.seed, EpiBranch._stream_key(state.rng, p.id), (:mass_action, 1)))
            ), reinfected
        )
    end

    @testset "a case's contacts with its own group do not move when the rate to the other does" begin
        function contacts_in_own_group(rate_to_other)
            spec = ModelSpec(
                MixingProcess(;
                    population = Population([60, 60]; groups = ["a", "b"]),
                    mixing_by = (:age,),
                    mixing = FrequencyDependent([4.0 rate_to_other; rate_to_other 4.0])
                );
                attributes = clinical_presentation(incubation_period = Gamma(2.0, 1.5)),
                interventions = [Isolation(delay = 1.0, duration = Inf)]
            )
            return simulate(
                spec; n_initial = 1, max_time = 30.0, rng = CommonRandomNumbers(8)
            ).individuals
        end
        # Until the first member of the other group is infected, in either run,
        # the same members of the case's own group are infected at the same times.
        function own_group_before_other(people, cut)
            root = only(p for p in people if is_infected(p) && p.parent_id == 0)
            return sort!(
                [
                    (p.id, p.infection_time) for p in people
                        if is_infected(p) && p.state[:age] == root.state[:age] &&
                        p.infection_time < cut
                ]
            )
        end
        function first_other(people)
            root = only(p for p in people if is_infected(p) && p.parent_id == 0)
            return minimum(
                p.infection_time for p in people
                    if is_infected(p) && p.state[:age] != root.state[:age]
            )
        end
        low, high = contacts_in_own_group(0.02), contacts_in_own_group(0.1)
        cut = min(first_other(low), first_other(high))
        shared = own_group_before_other(low, cut)
        @test length(shared) > 3
        @test shared == own_group_before_other(high, cut)
    end

    @testset "contacts sampled in time order follow each pair's own rate" begin
        # Fifty members over a window of 2.0. Odd ids meet the case at rate
        # 0.3 and even ids at half that, so each is contacted with
        # probability `1 - exp(-rate * window)`, at most once.
        group, bound, window, open_t = collect(101:150), 0.3, 2.0, 5.0
        pair_rate(id) = isodd(id) ? bound : bound / 2
        check_bound(rate) = rate <= bound
        rng = Xoshiro(3)
        draws = 4000
        odd, even = zeros(Int, draws), zeros(Int, draws)
        for draw in 1:draws
            contacts = Tuple{Int, Float64}[]
            EpiBranch._sample_contacts_in_time_order!(
                contacts, group, bound, bound, pair_rate, check_bound, nothing, open_t, window, rng
            )
            @assert allunique(first.(contacts))
            @assert all(c -> open_t < c[2] <= open_t + window, contacts)
            @assert issorted(last.(contacts))
            odd[draw] = count(c -> isodd(c[1]), contacts)
            even[draw] = count(c -> iseven(c[1]), contacts)
        end
        for (counts, rate) in ((odd, bound), (even, bound / 2))
            law = Binomial(25, -expm1(-rate * window))
            @test mean(counts) ≈ mean(law) atol = 4 * std(law) / sqrt(draws)
            @test var(counts) ≈ var(law) rtol = 0.15
        end

        # With no rate of their own, every member meets the case at `bound`.
        every = map(1:draws) do _
            contacts = Tuple{Int, Float64}[]
            EpiBranch._sample_contacts_in_time_order!(
                contacts, group, bound, bound, nothing, check_bound, nothing, open_t, window, rng
            )
            length(contacts)
        end
        law = Binomial(50, -expm1(-bound * window))
        @test mean(every) ≈ mean(law) atol = 4 * std(law) / sqrt(draws)
    end

    @testset "a long, unbounded or calendar window keeps a shorter one's contacts" begin
        spec = ModelSpec(HomogeneousProcess(transmission_rate = 0.5, population_size = 60))
        state = simulate(spec; n_initial = 1, max_time = 0.1, rng = Xoshiro(1))
        group, bound, open_t = collect(1:60), 0.3, 5.0
        function sample(window, rng, calendar = nothing)
            contacts = Tuple{Int, Float64}[]
            EpiBranch._sample_contacts!(
                contacts, state, group, bound, bound, false, open_t, window, calendar, rng
            )
            return contacts
        end
        # A window of 10 is three times what is sampled in time order, and the
        # rest is drawn for the members not yet contacted.
        window, draws = 10.0, 4000
        rng = Xoshiro(5)
        counts = map(1:draws) do _
            contacts = sample(window, rng)
            @assert allunique(first.(contacts))
            @assert all(c -> open_t < c[2] <= open_t + window, contacts)
            length(contacts)
        end
        law = Binomial(60, -expm1(-bound * window))
        @test mean(counts) ≈ mean(law) atol = 4 * std(law) / sqrt(draws)
        @test var(counts) ≈ var(law) rtol = 0.15

        for seed in 1:20
            short = sample(2.0, Xoshiro(seed))
            long = sample(window, Xoshiro(seed))
            @test !isempty(short) && long[1:length(short)] == short
        end

        # Beyond the part in time order, a shorter window keeps a subset of the
        # contacts of a longer one, an unbounded one included.
        for seed in 1:20
            medium = sample(6.0, Xoshiro(seed))
            long = sample(window, Xoshiro(seed))
            unbounded = sample(Inf, Xoshiro(seed))
            @test issubset(medium, long) && issubset(long, unbounded)
            @test length(unbounded) == 60
        end

        # A calendar is thinned against its bound.
        steps = Steps([8.0], [0.5, 1.0])
        for seed in 1:20
            short = sample(2.0, Xoshiro(seed), steps)
            long = sample(window, Xoshiro(seed), steps)
            @test long[1:length(short)] == short
            @test allunique(first.(long))
        end
    end

    @testset "a trace's delay and follow-up come from the pair's own stream" begin
        # Isolation, tracing with a drawn delay and a quarantine of drawn
        # length, with or without one unrelated draw from the shared sequence.
        function traced_run(extra, rng; population_size = nothing)
            interventions = AbstractIntervention[
                Isolation(delay = Exponential(2.0), duration = Inf),
                ContactTracing(
                    OnSymptomOnset(), 0.5, Exponential(1.0),
                    Quarantine(duration = Uniform(10.0, 14.0))
                ),
                extra...,
            ]
            model = population_size === nothing ?
                BranchingProcess(Poisson(1.8), Gamma(2.0, 2.0)) :
                BranchingProcess(Poisson(1.8), Gamma(2.0, 2.0); population_size)
            spec = ModelSpec(
                model;
                attributes = clinical_presentation(incubation_period = Gamma(2.0, 1.5)),
                interventions
            )
            return simulate(
                spec; n_initial = 5, max_cases = 300, max_time = 100.0, rng
            ).individuals
        end
        outcome(ind) = (
            ind.infection_time,
            get(ind.state, :_contact_trace_time, NaN),
            get(ind.state, :_quarantine_stretches, nothing),
        )
        same(a, b) = length(a) == length(b) &&
            all(isequal(outcome(x), outcome(y)) for (x, y) in zip(a, b))

        # A finite population adds the draw that decides whether a contact is
        # still susceptible.
        for population_size in (nothing, 400)
            traced = 0
            for seed in 1:10
                baseline = traced_run((), CommonRandomNumbers(seed); population_size)
                noisy = traced_run(
                    (_NoiseForOne(3),), CommonRandomNumbers(seed); population_size
                )
                traced += count(ind -> haskey(ind.state, :_contact_trace_time), baseline)
                @test same(baseline, noisy)
            end
            @test traced > 0
        end
    end

    @testset "a dose's delay and a person's eligibility come from their own stream" begin
        function vaccinated_run(vaccination, extra, rng)
            spec = ModelSpec(
                BranchingProcess(Poisson(1.8), Gamma(2.0, 2.0));
                attributes = clinical_presentation(incubation_period = Gamma(2.0, 1.5)),
                interventions = AbstractIntervention[
                    Isolation(delay = Exponential(2.0), duration = Inf),
                    ContactTracing(OnSymptomOnset(), 0.7, 0.5, RecordOnly()),
                    vaccination, extra...,
                ]
            )
            return simulate(
                spec; n_initial = 5, max_cases = 300, max_time = 100.0, rng
            ).individuals
        end
        dose_time(ind) =
            get(ind.state, EpiBranch._vaccination_time_key(:default), NaN)
        outcome(ind) = (
            ind.infection_time, dose_time(ind),
            get(ind.state, EpiBranch._immunity_time_key(:default), NaN),
        )
        for vaccination in (
                RingVaccination(
                    leaky_efficacy = 0.8, coverage = 0.7, dose_delay = Exponential(1.0),
                    delay_to_immunity = 2.0, eligibility_window = Uniform(5.0, 10.0)
                ),
                MassVaccination(
                    leaky_efficacy = 0.8, coverage = 0.5,
                    eligibility_time = Uniform(5.0, 15.0)
                ),
            )
            vaccinated = 0
            for seed in 1:10
                baseline = vaccinated_run(vaccination, (), CommonRandomNumbers(seed))
                noisy = vaccinated_run(
                    vaccination, (_NoiseForOne(3),), CommonRandomNumbers(seed)
                )
                vaccinated += count(!isnan ∘ dose_time, baseline)
                @test length(baseline) == length(noisy) &&
                    all(isequal(outcome(x), outcome(y)) for (x, y) in zip(baseline, noisy))
            end
            @test vaccinated > 0
        end
    end

    @testset "a risk's drawn values come from the pair's own stream" begin
        function risky_run(interventions, rng)
            spec = ModelSpec(
                BranchingProcess(Poisson(2.5), Gamma(2.0, 2.0));
                attributes = clinical_presentation(incubation_period = Gamma(2.0, 1.5)),
                interventions = AbstractIntervention[interventions...]
            )
            return simulate(spec; n_initial = 5, max_cases = 300, max_time = 60.0, rng).individuals
        end
        same(a, b) = length(a) == length(b) &&
            all(isequal(x.infection_time, y.infection_time) for (x, y) in zip(a, b))
        for risk in (_DrawnRisk(), _DrawnEventRisk(), _DrawnReleaseRisk())
            blocked = 0
            for seed in 1:10
                baseline = risky_run((risk,), CommonRandomNumbers(seed))
                noisy = risky_run((risk, _NoiseForOne(3)), CommonRandomNumbers(seed))
                blocked += count(!is_infected, baseline)
                @test same(baseline, noisy)
            end
            @test blocked > 0
        end
        # The same risk from a source of another type draws the same values.
        for seed in 1:10
            @test same(
                risky_run((_FixedRiskA(),), CommonRandomNumbers(seed)),
                risky_run((_FixedRiskB(),), CommonRandomNumbers(seed))
            )
        end
        # A wrapper that is always active draws what the intervention it wraps
        # would.
        leaky = Isolation(
            delay = Exponential(2.0), duration = Inf, post_isolation_transmission = 0.4
        )
        for seed in 1:10
            @test same(
                risky_run((leaky,), CommonRandomNumbers(seed)),
                risky_run(
                    (Scheduled(leaky; start_time = -1.0),), CommonRandomNumbers(seed)
                )
            )
        end
    end

    @testset "a source trace's delay and follow-up come from the pair's own stream" begin
        function source_traced_run(extra, rng)
            spec = ModelSpec(
                BranchingProcess(Poisson(1.8), Gamma(2.0, 2.0));
                attributes = clinical_presentation(incubation_period = Gamma(2.0, 1.5)),
                interventions = AbstractIntervention[
                    Isolation(delay = Exponential(2.0), duration = Inf),
                    SourceTracing(
                        OnSymptomOnset(), 0.5, Exponential(1.0),
                        Quarantine(duration = Uniform(10.0, 14.0))
                    ),
                    extra...,
                ]
            )
            return simulate(
                spec; n_initial = 5, max_cases = 300, max_time = 100.0, rng
            ).individuals
        end
        outcome(ind) = (
            ind.infection_time, get(ind.state, :_quarantine_stretches, nothing),
        )
        quarantined = 0
        for seed in 1:10
            baseline = source_traced_run((), CommonRandomNumbers(seed))
            noisy = source_traced_run((_NoiseForOne(3),), CommonRandomNumbers(seed))
            quarantined += count(ind -> haskey(ind.state, :_quarantine_stretches), baseline)
            @test length(baseline) == length(noisy) &&
                all(isequal(outcome(x), outcome(y)) for (x, y) in zip(baseline, noisy))
        end
        @test quarantined > 0
    end

    @testset "introduced cases arrive at times from their own stream" begin
        function stepped_arrivals(extra, rng)
            spec = ModelSpec(
                BranchingProcess(
                    Poisson(0.8), Gamma(2.0, 2.0); introductions = IntroducedCases(rate = 0.5)
                );
                attributes = clinical_presentation(incubation_period = Gamma(2.0, 1.5)),
                interventions = AbstractIntervention[extra...]
            )
            state = simulate(spec; n_initial = 2, max_time = 10.0, rng)
            state = simulate(spec, state; max_time = 30.0)
            return sort!(
                [
                    ind.infection_time for ind in state.individuals
                        if get(ind.state, :infection_route, nothing) === :arrival
                ]
            )
        end
        for seed in 1:10
            baseline = stepped_arrivals((), CommonRandomNumbers(seed))
            @test any(>(10.0), baseline)
            @test baseline == stepped_arrivals((_NoiseForOne(3),), CommonRandomNumbers(seed))
        end
    end

    @testset "a contact's susceptibility in a finite population comes from the pair's own stream" begin
        function finite_run(extra, rng)
            spec = ModelSpec(
                BranchingProcess(Poisson(1.8), Gamma(2.0, 2.0); population_size = 400);
                interventions = AbstractIntervention[extra...]
            )
            return simulate(spec; n_initial = 5, max_cases = 300, max_time = 100.0, rng).individuals
        end
        for seed in 1:10
            baseline = finite_run((), CommonRandomNumbers(seed))
            noisy = finite_run((_NoiseForOne(3),), CommonRandomNumbers(seed))
            @test length(baseline) == length(noisy)
            @test [ind.infection_time for ind in baseline] ==
                [ind.infection_time for ind in noisy]
        end
    end

    @testset "population characteristics draw from a per-person stream" begin
        attrs = [
            demographics(age_distribution = Uniform(0, 90)),
            clinical_presentation(
                incubation_period = LogNormal(1.6, 0.5), prob_asymptomatic = 0.3
            ),
            groups(5),
        ]
        spec(ivs) = ModelSpec(
            BranchingProcess(Poisson(0.0), Exponential(5.0));
            attributes = attrs, interventions = ivs
        )
        run_sim(ivs, rng) = simulate(spec(ivs); n_initial = 5, rng = rng).individuals

        # Under `CommonRandomNumbers`, each person's age, symptom status,
        # incubation period and group come from their own stream, so an
        # unrelated draw for another person changes nothing about them.
        baseline_crn = run_sim(AbstractIntervention[], CommonRandomNumbers(42))
        noisy_crn = run_sim([_NoiseForOne(1)], CommonRandomNumbers(42))
        for i in 1:5
            @test baseline_crn[i].state[:age] == noisy_crn[i].state[:age]
            @test baseline_crn[i].state[:sex] == noisy_crn[i].state[:sex]
            @test baseline_crn[i].state[:asymptomatic] == noisy_crn[i].state[:asymptomatic]
            @test isequal(
                baseline_crn[i].state[:incubation_period],
                noisy_crn[i].state[:incubation_period]
            )
            @test baseline_crn[i].state[:group] == noisy_crn[i].state[:group]
        end
    end

    @testset "group_attribute draws from a per-group stream" begin
        attrs = [groups(5), group_attribute(:risk; value = Beta(2, 2))]
        spec(ivs) = ModelSpec(
            BranchingProcess(Poisson(0.0), Exponential(5.0));
            attributes = attrs, interventions = ivs
        )
        run_sim(ivs, rng) = simulate(spec(ivs); n_initial = 5, rng = rng).individuals

        # Under `CommonRandomNumbers`, a group's shared value comes from its
        # own stream. An unrelated draw for another person leaves it
        # unchanged, whichever member happens to populate the cache first.
        baseline_crn = run_sim(AbstractIntervention[], CommonRandomNumbers(42))
        noisy_crn = run_sim([_NoiseForOne(1)], CommonRandomNumbers(42))
        for i in 1:5
            @test baseline_crn[i].state[:risk] == noisy_crn[i].state[:risk]
        end
    end

    @testset "a prevented infection removes only its own subtree" begin
        process = BranchingProcess(NegBin(1.5, 0.3), Exponential(5.0))
        attrs = clinical_presentation(incubation_period = LogNormal(1.6, 0.5))
        size_of(s) = count(is_infected, s.individuals)
        runs(ivs) = size_of.(
            simulate(
                ModelSpec(process; attributes = attrs, interventions = ivs),
                100; max_cases = 500, rng = CommonRandomNumbers(1)
            )
        )
        none = runs(AbstractIntervention[])
        no_effect = runs([Isolation(delay = 1.0e6, duration = Inf)])
        late = runs([Isolation(delay = 10.0, duration = Inf)])
        @test none == no_effect
        @test all(late .<= none)
        @test any(late .< none)
    end

    @testset "seeded people and replicate seeds do not move with unrelated draws" begin
        process = HomogeneousProcess(; transmission_rate = 1.0, population_size = 200)
        seeded(s) = sort([ind.id for ind in s.individuals if ind.infection_time == 0.0])
        for seed in 1:5
            a = CommonRandomNumbers(seed)
            b = CommonRandomNumbers(seed)
            rand(b, 7)
            sa = simulate(process; n_initial = 5, max_time = 0.0, rng = a)
            sb = simulate(process; n_initial = 5, max_time = 0.0, rng = b)
            @test seeded(sa) == seeded(sb)
        end
        first_sizes(n) = [
            seeded(s)
                for s in simulate(
                    process, n; n_initial = 5, max_time = 0.0, rng = CommonRandomNumbers(3)
                )
        ]
        @test first_sizes(3) == first_sizes(5)[1:3]
        threaded(n) = EpiBranch._simulate_n_threaded(
            rng -> seeded(simulate(process; n_initial = 5, max_time = 0.0, rng)),
            Vector{Int}, n, CommonRandomNumbers(3)
        )
        @test threaded(3) == threaded(5)[1:3]
    end

    @testset "copy is independent and keeps positions" begin
        c = CommonRandomNumbers(7)
        rand(c)
        rand(EpiBranch.stream(c, 1, :a))
        d = copy(c)
        expected = (rand(copy(c)), rand(EpiBranch.stream(copy(c), 1, :a)))
        @test (rand(d), rand(EpiBranch.stream(d, 1, :a))) == expected
        # Drawing from the copy leaves the original where it was.
        @test (rand(c), rand(EpiBranch.stream(c, 1, :a))) == expected
    end

    @testset "runs with a progression step other than Transition" begin
        process = HomogeneousProcess(; transmission_rate = 4.0, population_size = 50)
        run_it() = simulate(
            ModelSpec(process; progression = [Recovery(delay = Exponential(3.0))]);
            rng = CommonRandomNumbers(1)
        ).cumulative_cases
        @test run_it() == run_it()
    end
end
