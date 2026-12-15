# A vaccination defined outside the package, taking part in the shared
# vaccination machinery only by holding an effect.
struct _TestCampaignVaccination{V <: AbstractVaccineEffect} <: AbstractVaccination
    effect::V
    campaign_time::Float64
end

EpiBranch.vaccine_effect(v::_TestCampaignVaccination) = v.effect
EpiBranch.time_aware(::_TestCampaignVaccination) = false
EpiBranch.resolves_under_capacity(::_TestCampaignVaccination) = false
EpiBranch.discovers_actions(::_TestCampaignVaccination) = true
function EpiBranch.intervention_actions(v::_TestCampaignVaccination, state, candidates)
    return [EpiBranch.dose_action(v, ind, v.campaign_time) for ind in candidates]
end

# An effect with only the two required hooks: a dose blocks every exposure from
# day 3 with the probability drawn for the person.
struct _TestBareEffect <: AbstractVaccineEffect
    protection::Float64
end
EpiBranch.draw_protection(e::_TestBareEffect, rng, ind) = e.protection
EpiBranch.blocked_probability(::_TestBareEffect, draw, dt) = dt >= 3.0 ? draw : 0.0

# The share of the contacts of an index case that a vaccination given at day 0
# blocks, read from the first generation of a branching process with `Poisson(R)`
# offspring and exponential generation times of mean `generation`. Every contact
# is exposed once, at the generation time after the index case's infection.
function _blocked_share(vaccination; generation = 5.0, R = 2.0, n = 20000, seed = 1)
    model = ModelSpec(
        BranchingProcess(Poisson(R), Exponential(generation));
        interventions = [vaccination]
    )
    state = simulate(
        model; n_initial = n, rng = StableRNG(seed), stopping_rules = [MaxGenerations(1)]
    )
    # A blocked contact stays in the record, uninfected.
    contacts = count(ind -> ind.parent_id != 0, individuals(state))
    infected = state.cumulative_cases - n
    return 1 - infected / contacts
end

@testset "VaccineEffect" begin
    @testset "Waning is shared by built-in and custom vaccinations" begin
        decay = dt -> exp(-dt / 30)
        effect = VaccineEffect(leaky_efficacy = 0.8, leaky_waning = decay)
        custom = _TestCampaignVaccination(effect, 0.0)
        @test EpiBranch.leaky_waning(custom) === decay
        for v in (
                RingVaccination(leaky_efficacy = 0.8, leaky_waning = decay),
                GroupVaccination(leaky_efficacy = 0.8, leaky_waning = decay),
                MassVaccination(leaky_efficacy = 0.8, leaky_waning = decay, eligibility_time = 0.0),
            )
            @test EpiBranch.vaccine_effect(v).leaky_waning === decay
            @test EpiBranch.leaky_waning(v) === v.leaky_waning === decay
        end
    end

    @testset "Keyword constructors build the shared effect" begin
        rv = RingVaccination(
            leaky_efficacy = 0.7, delay_to_immunity = 14.0,
            disease_efficacy = (died = 0.3,), dose_label = :prime,
            coverage = 0.9, dose_delay = 2.0
        )
        effect = EpiBranch.vaccine_effect(rv)
        @test effect isa VaccineEffect
        @test effect isa AbstractVaccineEffect
        @test effect.leaky_efficacy == 0.7
        @test effect.delay_to_immunity === 14.0
        @test EpiBranch.delay_to_immunity(rv) === 14.0
        @test effect.disease_efficacy == (died = 0.3,)
        @test effect.all_or_nothing_efficacy == 1
        @test effect.all_or_nothing_duration == Inf
        @test effect.leaky_waning === nothing
        @test effect.dose_label === :prime
        @test rv.dose_delay === 2.0

        # A distribution or a function is held as given, for the draw made when
        # the dose is recorded.
        vary = RingVaccination(
            leaky_efficacy = Beta(2, 2), delay_to_immunity = Uniform(7.0, 21.0),
            disease_efficacy = (died = (rng, ind) -> 0.4,),
            all_or_nothing_duration = Exponential(30.0)
        )
        @test vary.leaky_efficacy == Beta(2, 2)
        @test EpiBranch.delay_to_immunity(vary) == Uniform(7.0, 21.0)
        @test EpiBranch.disease_efficacy(vary).died(nothing, nothing) == 0.4
        @test EpiBranch.all_or_nothing_duration(vary) == Exponential(30.0)

        mv = MassVaccination(leaky_efficacy = Beta(2, 2), eligibility_time = 5.0)
        @test EpiBranch.vaccine_effect(mv) == VaccineEffect(leaky_efficacy = Beta(2, 2))
        gv = GroupVaccination(leaky_efficacy = 0.6, delay_to_immunity = 3.0)
        @test EpiBranch.vaccine_effect(gv) ==
            VaccineEffect(leaky_efficacy = 0.6, delay_to_immunity = 3.0)

        # An effect of one's own goes in through `effect`.
        bare = _TestBareEffect(0.5)
        for v in (
                RingVaccination(effect = bare),
                GroupVaccination(effect = bare),
                MassVaccination(effect = bare, eligibility_time = 1.0),
            )
            @test EpiBranch.vaccine_effect(v) === bare
        end
        @test_throws ArgumentError RingVaccination(effect = bare, leaky_efficacy = 0.5)
        @test_throws ArgumentError RingVaccination(effect = 0.5)
    end

    @testset "Effect parameters read as properties of every vaccination" begin
        for v in (
                RingVaccination(leaky_efficacy = 0.8, disease_efficacy = (died = 0.2,)),
                MassVaccination(
                    leaky_efficacy = 0.8, eligibility_time = 1.0,
                    disease_efficacy = (died = 0.2,)
                ),
                GroupVaccination(leaky_efficacy = 0.8, disease_efficacy = (died = 0.2,)),
            )
            @test v.leaky_efficacy == EpiBranch.leaky_efficacy(v) == 0.8
            @test v.disease_efficacy == EpiBranch.disease_efficacy(v) == (died = 0.2,)
            @test v.all_or_nothing_efficacy == EpiBranch.all_or_nothing_efficacy(v) == 1
            @test v.delay_to_immunity == EpiBranch.delay_to_immunity(v) == 0.0
            @test v.dose_label === EpiBranch.dose_label(v) === :default
            @test issubset(fieldnames(VaccineEffect), propertynames(v))
            @test (@inferred (x -> x.leaky_efficacy)(v)) == 0.8
        end
        # Asking an effect of one's own for a built-in parameter names the effect.
        custom = _TestCampaignVaccination(_TestBareEffect(0.5), 0.0)
        err = try
            EpiBranch.leaky_efficacy(custom)
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("_TestBareEffect", err.msg)
    end

    @testset "A misspelt keyword names the vaccination and its keywords" begin
        @test_throws UndefKeywordError RingVaccination()
        @test_throws UndefKeywordError MassVaccination(leaky_efficacy = 0.5)
        typos = [
            () -> RingVaccination(leaky_efficacy = 0.5, dose_dely = 2.0),
            () -> RingVaccination(leaky_efficacy = 0.5, coverge = 0.5),
            () -> RingVaccination(leaky_efficacy = 0.5, requires_dse = :prime),
            () -> RingVaccination(leaky_efficacy = 0.5, eligibilty_window = 3.0),
            () -> MassVaccination(
                leaky_efficacy = 0.5, eligibility_time = 1.0,
                group_key = :community
            ),
            () -> GroupVaccination(leaky_efficacy = 0.5, eligibility_time = 1.0),
        ]
        for make in typos
            err = try
                make()
            catch e
                e
            end
            @test err isa ArgumentError
            # The message names the type the caller wrote, not `VaccineEffect`,
            # and lists the keywords it does take.
            @test occursin("Vaccination has no keyword argument", err.msg)
            @test occursin("`leaky_efficacy`", err.msg)
            @test !occursin("VaccineEffect", err.msg)
        end
    end

    @testset "A removed keyword names its replacement" begin
        renamed = (
            (:efficacy, 0.5, "leaky_efficacy"),
            (:per_exposure_efficacy, 0.5, "leaky_efficacy"),
            (:take, 0.5, "all_or_nothing_efficacy"),
            (:response, 0.5, "all_or_nothing_efficacy"),
            (:waning, dt -> 1.0, "leaky_waning"),
            (:mode, nothing, "effect"),
            (:severity_efficacy, 0.5, "disease_efficacy"),
            (:symptom_efficacy, 0.5, "disease_efficacy"),
        )
        for (name, value, replacement) in renamed
            for make in (
                    kw -> VaccineEffect(; leaky_efficacy = 0.5, kw...),
                    kw -> RingVaccination(; leaky_efficacy = 0.5, kw...),
                    kw -> GroupVaccination(; leaky_efficacy = 0.5, kw...),
                    kw -> MassVaccination(; leaky_efficacy = 0.5, eligibility_time = 0.0, kw...),
                )
                err = try
                    make((; name => value))
                catch e
                    e
                end
                @test err isa ArgumentError
                @test occursin(replacement, err.msg)
            end
        end
        @test_throws UndefKeywordError VaccineEffect()
    end

    @testset "show prints the constructor keywords" begin
        rv = RingVaccination(leaky_efficacy = 0.9, dose_label = :boost, requires_dose = :prime)
        @test repr(rv) ==
            "RingVaccination(leaky_efficacy = 0.9, infectiousness_efficacy = 0.0, " *
            "leaky_waning = nothing, " *
            "all_or_nothing_efficacy = 1, all_or_nothing_duration = Inf, " *
            "disease_efficacy = NamedTuple(), delay_to_immunity = 0.0, " *
            "dose_label = :boost, coverage = 1.0, dose_delay = 0.0, " *
            "requires_dose = :prime, eligibility_window = Inf, " *
            "post_exposure_efficacy = 0.0)"
        # A distributional parameter prints where a scalar one did.
        @test occursin(
            "delay_to_immunity = Uniform",
            repr(
                MassVaccination(
                    leaky_efficacy = 0.5, eligibility_time = 1.0,
                    delay_to_immunity = Uniform(7.0, 21.0)
                )
            )
        )
        for v in (
                rv, MassVaccination(leaky_efficacy = 0.5, eligibility_time = 3.0),
                GroupVaccination(leaky_efficacy = 0.5, group_key = :community),
                RingVaccination(
                    leaky_efficacy = 0.5, all_or_nothing_efficacy = 0.4,
                    all_or_nothing_duration = Exponential(9.0),
                    disease_efficacy = (died = 0.5, symptomatic = 0.2)
                ),
            )
            @test eval(Meta.parse(repr(v))) == v
        end
        # An effect of one's own prints as itself.
        @test occursin(
            "effect = ", repr(RingVaccination(effect = _TestBareEffect(0.5)))
        )
    end

    @testset "A revised dose moves to a later date unless the vaccination says otherwise" begin
        # `_TestCampaignVaccination` keeps the default `may_move_dose`; a ring
        # vaccination keeps its earlier-only rule.
        function revise(v, first_at, later_at)
            ind = Individual(id = 2, parent_id = 1, infection_time = 0.0)
            EpiBranch.initialise_individual!(v, ind, nothing)
            state = (rng = StableRNG(1),)
            EpiBranch.revisable_dose_action(v, ind, 1.0, first_at).claim!(ind, first_at, state)
            EpiBranch.revisable_dose_action(v, ind, 2.0, later_at).claim!(ind, later_at, state)
            return ind.state[EpiBranch._vaccination_time_key(EpiBranch.dose_label(v))]
        end
        custom = _TestCampaignVaccination(VaccineEffect(leaky_efficacy = 1.0), 0.0)
        @test EpiBranch.may_move_dose(custom, 3.0, 5.0)
        @test revise(custom, 3.0, 5.0) == 5.0
        @test revise(custom, 5.0, 3.0) == 3.0
        rv = RingVaccination(leaky_efficacy = 1.0)
        @test !EpiBranch.may_move_dose(rv, 3.0, 5.0)
        @test revise(rv, 3.0, 5.0) == 3.0
        @test revise(rv, 5.0, 3.0) == 3.0
    end

    @testset "A user-defined vaccination inherits the shared machinery" begin
        v = _TestCampaignVaccination(
            VaccineEffect(
                leaky_efficacy = 1.0, disease_efficacy = (died = 0.5,),
                delay_to_immunity = 2.0, dose_label = :campaign
            ),
            4.0
        )
        contact = Individual(id = 2, parent_id = 1, infection_time = 10.0)
        EpiBranch.initialise_individual!(v, contact, nothing)
        @test !is_vaccinated(contact; dose_label = :campaign)

        EpiBranch._record_vaccination!(v, contact, 4.0, StableRNG(1))
        @test is_vaccinated(contact; dose_label = :campaign)
        @test immunity_time(contact; dose_label = :campaign) == 6.0
        @test disease_efficacy(contact, :died; dose_label = :campaign) == 0.5

        risk = EpiBranch.competing_risk(v, Individual(id = 1), contact, nothing)
        @test risk.event_time == 6.0
        @test risk.block_probability == 1.0

        # A ring dose can require the campaign dose once it is listed first.
        boost = RingVaccination(leaky_efficacy = 0.5, requires_dose = :campaign)
        @test EpiBranch._validate_dose_schedule([v, boost]) === nothing
        @test_throws ArgumentError EpiBranch._validate_dose_schedule([boost, v])

        # Fully effective immunity from day 0 blocks every exposure.
        model = ModelSpec(
            BranchingProcess(Poisson(3.0), Exponential(5.0));
            interventions = [_TestCampaignVaccination(VaccineEffect(leaky_efficacy = 1.0), 0.0)]
        )
        results = simulate(model, 20; max_cases = 100, rng = StableRNG(3))
        @test all(s -> s.cumulative_cases == 1, results)
    end

    @testset "A user-defined vaccination uses the public action protocol" begin
        v = _TestCampaignVaccination(VaccineEffect(leaky_efficacy = 0.7), 5.0)

        # Without methods of its own it counts under its dose label.
        @test EpiBranch.capacity_key(v) == :vaccinated
        @test EpiBranch.capacity_time_key(v) == :vaccination_time

        contact = Individual(id = 2, parent_id = 1, infection_time = 10.0)
        EpiBranch.initialise_individual!(v, contact, nothing)
        @test !is_vaccinated(contact)

        actions = EpiBranch.intervention_actions(v, nothing, [contact])
        @test only(actions) isa EpiBranch.InterventionAction
        state = (; rng = StableRNG(1))
        EpiBranch.apply_actions!(v, state, [contact])
        @test is_vaccinated(contact)
        @test contact.state[:vaccination_time] == 5.0

        # `record_dose!`, unlike `_record_vaccination!`, skips a person already
        # given this dose rather than redrawing their protection.
        stored_efficacy = vaccine_efficacy(contact)
        EpiBranch.record_dose!(v, contact, 9.0, (; rng = StableRNG(2)))
        @test vaccine_efficacy(contact) == stored_efficacy
        @test contact.state[:vaccination_time] == 5.0

        # A custom vaccination built on `intervention_actions` is admitted by
        # `CapacityConstrained` exactly as `MassVaccination` is.
        cc = CapacityConstrained(
            _TestCampaignVaccination(VaccineEffect(leaky_efficacy = 0.7), 5.0);
            budget_per_period = 1.0
        )
        contacts = [Individual(id = i, parent_id = 1, infection_time = 10.0) for i in 1:3]
        for ind in contacts
            EpiBranch.initialise_individual!(cc.intervention, ind, nothing)
        end
        cc_state = empty_state(BranchingProcess(Poisson(0.0)); rng = StableRNG(1))
        append!(individuals(cc_state), contacts)
        EpiBranch.apply_actions!(cc, cc_state, contacts)
        @test count(is_vaccinated, contacts) == 1
    end
end

@testset "Leaky and all-or-nothing protection" begin
    record(v, seed; label = :default) = begin
        contact = Individual(id = seed, parent_id = 0, infection_time = 10.0)
        EpiBranch._record_vaccination!(v, contact, 0.0, StableRNG(seed))
        contact
    end

    @testset "all_or_nothing_efficacy = e with leaky_efficacy = 1 is an all-or-nothing vaccine" begin
        # At 1.0 every dose protects: a certain block from immunity time on.
        full = RingVaccination(all_or_nothing_efficacy = 1.0, leaky_efficacy = 1.0)
        protected = record(full, 1)
        @test vaccine_efficacy(protected) == 1.0
        risk = EpiBranch.competing_risk(full, Individual(id = 1), protected, nothing)
        @test risk.block_probability == 1.0

        # At 0.0 nobody is protected: no risk is built at all, so the person is
        # exposed exactly as an unvaccinated contact.
        none = RingVaccination(all_or_nothing_efficacy = 0.0, leaky_efficacy = 1.0)
        unprotected = record(none, 1)
        @test vaccine_efficacy(unprotected) == 0.0
        @test EpiBranch.competing_risk(none, Individual(id = 1), unprotected, nothing) ===
            nothing

        # At an intermediate share the stored value is always 0 or 1, and people
        # are protected with roughly that probability.
        half = RingVaccination(all_or_nothing_efficacy = 0.5, leaky_efficacy = 1.0)
        draws = [vaccine_efficacy(record(half, i)) for i in 1:1000]
        @test all(x -> x == 0.0 || x == 1.0, draws)
        @test 0.4 < count(==(1.0), draws) / length(draws) < 0.6

        # The stored value is the sampled protection itself, whatever it is.
        leaky = RingVaccination(leaky_efficacy = 0.5)
        @test vaccine_efficacy(record(leaky, 1)) == 0.5
        # A leaky dose, a dose with waning and one whose protection ends are not
        # declared standing: a later exposure could get a smaller block.
        @test !EpiBranch.standing_block(RingVaccination(leaky_efficacy = 0.9))
        @test !EpiBranch.standing_block(
            RingVaccination(
                all_or_nothing_efficacy = 0.5, leaky_efficacy = 1.0,
                leaky_waning = dt -> exp(-dt / 30)
            )
        )
        @test !EpiBranch.standing_block(
            RingVaccination(leaky_efficacy = 1.0, all_or_nothing_duration = Exponential(9.0))
        )
        # Protection 1 without either is a certain, constant block for a protected person.
        @test EpiBranch.standing_block(RingVaccination(leaky_efficacy = 1.0))
        @test EpiBranch.standing_block(
            RingVaccination(all_or_nothing_efficacy = 0.5, leaky_efficacy = 1.0)
        )
        # An effect of one's own is never declared.
        @test !EpiBranch.standing_block(RingVaccination(effect = _TestBareEffect(1.0)))
    end

    @testset "all_or_nothing_efficacy is the share of vaccinated people protected" begin
        @test_throws ArgumentError VaccineEffect(leaky_efficacy = 0.5, all_or_nothing_efficacy = 1.2)
        @test_throws ArgumentError VaccineEffect(leaky_efficacy = 0.5, all_or_nothing_efficacy = -0.1)
        @test_throws ArgumentError VaccineEffect(
            leaky_efficacy = 0.5, all_or_nothing_efficacy = Beta(2, 2)
        )
        @test_throws ArgumentError VaccineEffect(
            leaky_efficacy = 0.5, all_or_nothing_efficacy = (rng, ind) -> 0.5
        )
        @test VaccineEffect(leaky_efficacy = 0.5).all_or_nothing_efficacy == 1
        @test EpiBranch.all_or_nothing_efficacy(
            RingVaccination(leaky_efficacy = 0.5, all_or_nothing_efficacy = 0.3)
        ) == 0.3

        stored(v, seed) = vaccine_efficacy(record(v, seed))
        rv = RingVaccination(leaky_efficacy = 0.8, all_or_nothing_efficacy = 0.6)
        draws = [stored(rv, i) for i in 1:2000]
        @test all(x -> x == 0.0 || x == 0.8, draws)
        @test 0.55 < count(==(0.8), draws) / length(draws) < 0.65

        # The limits: 1 is the leaky effect alone, 0 protects nobody.
        full = RingVaccination(leaky_efficacy = 0.8, all_or_nothing_efficacy = 1)
        alone = RingVaccination(leaky_efficacy = 0.8)
        @test [stored(full, i) for i in 1:50] == [stored(alone, i) for i in 1:50]
        nobody = RingVaccination(leaky_efficacy = 0.8, all_or_nothing_efficacy = 0)
        @test all(i -> stored(nobody, i) == 0.0, 1:50)

        # A dose recorded before the run is drawn the same way.
        prior(eff) = Individual(
            id = 1,
            state = Dict{Symbol, Any}(
                :vaccinated => true, :vaccination_time => -10.0, :vaccine_efficacy => eff
            )
        )
        half = RingVaccination(leaky_efficacy = 1.0, all_or_nothing_efficacy = 0.5)
        prior_draws = map(1:1000) do i
            ind = prior(1.0)
            EpiBranch.initialise_individual!(half, ind, (; rng = StableRNG(i)))
            vaccine_efficacy(ind)
        end
        @test all(x -> x == 0.0 || x == 1.0, prior_draws)
        @test 0.4 < count(==(1.0), prior_draws) / length(prior_draws) < 0.6
        for (share, expected) in ((1.0, 0.8), (0.0, 0.0))
            v = RingVaccination(leaky_efficacy = 0.8, all_or_nothing_efficacy = share)
            ind = prior(0.8)
            EpiBranch.initialise_individual!(v, ind, (; rng = StableRNG(1)))
            @test vaccine_efficacy(ind) == expected
        end

        # Two vaccinations with the same label draw whether a prior dose protects
        # once, so the share protected is r.
        rv1 = RingVaccination(leaky_efficacy = 1.0, all_or_nothing_efficacy = 0.5)
        rv2 = RingVaccination(leaky_efficacy = 1.0, all_or_nothing_efficacy = 0.5)
        twice = map(1:2000) do i
            ind = prior(1.0)
            st = (; rng = StableRNG(i))
            EpiBranch.initialise_individual!(rv1, ind, st)
            EpiBranch.initialise_individual!(rv2, ind, st)
            vaccine_efficacy(ind)
        end
        @test 0.45 < count(==(1.0), twice) / length(twice) < 0.55
    end

    @testset "Protection that is not drawn carries no state" begin
        # A dose that protects everyone adds no keys beyond the dose's own.
        ind = record(RingVaccination(leaky_efficacy = 0.5), 1)
        @test !haskey(ind.state, :disease_efficacy)
        @test vaccine_efficacy(ind) == 0.5
    end

    @testset "A person the vaccine does not protect gets none of the dose's effects" begin
        onward(v, ind) = EpiBranch.blocked_onward_probability(
            EpiBranch.vaccine_effect(v), EpiBranch._dose_draw(EpiBranch.vaccine_effect(v), ind, :default), 1.0
        )
        rv = RingVaccination(
            leaky_efficacy = 0.5,
            disease_efficacy = (died = 0.6, symptomatic = 1.0),
            post_exposure_efficacy = 0.4, infectiousness_efficacy = 0.3,
            all_or_nothing_efficacy = 0.5
        )
        effects(ind) = (
            vaccine_efficacy(ind), disease_efficacy(ind, :died),
            disease_efficacy(ind, :symptomatic), EpiBranch._post_exposure_efficacy(rv, ind),
            onward(rv, ind),
        )
        outcomes = [effects(record(rv, i)) for i in 1:1000]
        # Infectiousness protection applies to every vaccinated case.
        @test all(
            o -> o == (0.5, 0.6, 1.0, 0.4, 0.3) || o == (0.0, 0.0, 0.0, 0.0, 0.3), outcomes
        )
        @test 0.45 < count(==((0.5, 0.6, 1.0, 0.4, 0.3)), outcomes) / length(outcomes) < 0.55

        # A dose recorded before the run is drawn the same way, for every effect.
        prior() = Individual(
            id = 1,
            state = Dict{Symbol, Any}(
                :vaccinated => true, :vaccination_time => -10.0,
                :vaccine_efficacy => 0.5, :disease_efficacy => (died = 0.6,),
            )
        )
        none = RingVaccination(
            leaky_efficacy = 0.5, disease_efficacy = (died = 0.6,), post_exposure_efficacy = 0.4,
            infectiousness_efficacy = 0.3, all_or_nothing_efficacy = 0.0
        )
        ind = prior()
        EpiBranch.initialise_individual!(none, ind, (; rng = StableRNG(1)))
        @test vaccine_efficacy(ind) == 0.0
        @test disease_efficacy(ind, :died) == 0.0
        @test EpiBranch._post_exposure_efficacy(none, ind) == 0.0
        @test onward(none, ind) == 0.3
        everyone = RingVaccination(
            leaky_efficacy = 0.5, disease_efficacy = (died = 0.6,), post_exposure_efficacy = 0.4,
            infectiousness_efficacy = 0.3, all_or_nothing_efficacy = 1.0
        )
        ind = prior()
        EpiBranch.initialise_individual!(everyone, ind, (; rng = StableRNG(1)))
        @test vaccine_efficacy(ind) == 0.5
        @test disease_efficacy(ind, :died) == 0.6
        @test EpiBranch._post_exposure_efficacy(everyone, ind) == 0.4
        @test onward(everyone, ind) == 0.3
    end

    @testset "A person the vaccine does not protect reads zero from dose_value" begin
        # A per-dose effect a vaccination type writes itself, outside the package.
        key(label) = EpiBranch._labelled_key(:custom_effect, label)
        v = RingVaccination(all_or_nothing_efficacy = 0.5, leaky_efficacy = 1.0)
        reads = map(1:400) do i
            ind = record(v, i)
            ind.state[key(:default)] = 0.7
            (
                vaccine_efficacy(ind),
                EpiBranch.dose_value(0.3, key, :default, ind),
                EpiBranch.dose_value(Beta(2, 2), key, :default, ind),
            )
        end
        @test all(r -> r[2] == (r[1] == 1.0 ? 0.3 : 0.0), reads)
        @test all(r -> r[3] == (r[1] == 1.0 ? 0.7 : 0.0), reads)
        # A person with no dose reads the value itself.
        bare = Individual(id = 1, parent_id = 0, infection_time = 10.0)
        @test EpiBranch.dose_value(0.3, key, :default, bare) == 0.3
    end

    @testset "A protected person's leaky protection wanes from their immunity date" begin
        decay = dt -> exp(-dt / 30)
        rv = RingVaccination(
            all_or_nothing_efficacy = 0.5, leaky_efficacy = 1.0, leaky_waning = decay
        )
        draws = [record(rv, i) for i in 1:50]
        for ind in draws
            ind.infection_time = 40.0
        end
        protected = filter(ind -> vaccine_efficacy(ind) == 1.0, draws)
        @test !isempty(protected)
        for ind in protected
            risk = EpiBranch.competing_risk(rv, Individual(id = 1), ind, nothing)
            @test risk.block_probability(StableRNG(1), nothing, ind, nothing) ≈ decay(40.0)
        end
    end

    @testset "Branching process: leaky and all-or-nothing agree in distribution" begin
        # Every contact on a branching process is exposed exactly once, so the
        # marginal probability a vaccinated contact escapes infection is the
        # same for a leaky vaccine with `leaky_efficacy = e` and an all-or-nothing
        # one with `all_or_nothing_efficacy = e`. Vaccinating everyone before the
        # outbreak lets the dose act on every exposure, so both must change
        # containment by the same amount.
        function containment(share, protection, seed)
            mv = MassVaccination(
                all_or_nothing_efficacy = share, leaky_efficacy = protection,
                eligibility_time = 0.0
            )
            results = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(2.0), Exponential(5.0));
                    interventions = [mv]
                ),
                2000; max_cases = 200, rng = StableRNG(seed)
            )
            return containment_probability(results).proportion
        end
        unvaccinated = containment(1.0, 0.0, 101)
        leaky = containment(1.0, 0.4, 102)
        all_or_nothing = containment(0.4, 1.0, 103)
        @test leaky > unvaccinated + 0.3
        @test isapprox(leaky, all_or_nothing; atol = 0.05)
    end
end

@testset "Leaky and all-or-nothing protection in simulation" begin
    mass(; kw...) = MassVaccination(; eligibility_time = 0.0, kw...)

    @testset "each limit blocks the share the parameters give" begin
        @test _blocked_share(mass(leaky_efficacy = 0.0)) ≈ 0.0 atol = 0.0
        @test _blocked_share(mass(leaky_efficacy = 1.0)) ≈ 1.0 atol = 0.0
        @test _blocked_share(mass(leaky_efficacy = 0.4)) ≈ 0.4 atol = 0.012
        @test _blocked_share(mass(leaky_efficacy = 1.0, all_or_nothing_efficacy = 0.4)) ≈ 0.4 atol = 0.012
        @test _blocked_share(mass(leaky_efficacy = 0.5, all_or_nothing_efficacy = 0.4)) ≈ 0.2 atol = 0.012
        @test _blocked_share(mass(leaky_efficacy = 0.5, all_or_nothing_efficacy = 0.0)) ≈ 0.0 atol = 0.0
    end

    @testset "a vaccine whose per-exposure protection is 1 - x with x ~ Beta(0.27, 0.49)" begin
        # `1 - x` is `Beta(0.49, 0.27)`, drawn once per person.
        law = Beta(0.49, 0.27)
        @test _blocked_share(mass(leaky_efficacy = law)) ≈ mean(law) atol = 0.012
        # Each person keeps their own draw, so the draws vary between people.
        state = simulate(
            ModelSpec(
                BranchingProcess(Poisson(2.0), Exponential(5.0));
                interventions = [mass(leaky_efficacy = law)]
            );
            n_initial = 200, rng = StableRNG(2), stopping_rules = [MaxGenerations(1)]
        )
        efficacies = [vaccine_efficacy(ind) for ind in individuals(state) if ind.parent_id == 0]
        @test length(unique(efficacies)) > 100
        @test all(0 .<= efficacies .<= 1)
    end

    @testset "leaky_waning scales leaky_efficacy from immunity" begin
        # An exposure at the generation time T, exponential with mean 5, after
        # immunity: the share blocked is E[x exp(-T/10)] = x / (1 + 5/10).
        waned = mass(leaky_efficacy = 0.9, leaky_waning = dt -> exp(-dt / 10))
        @test _blocked_share(waned) ≈ 0.9 / 1.5 atol = 0.012
        # With a delay to immunity the clock starts when it develops: nothing is
        # blocked before, and E[x exp(-(T - d)/10); T > d] after.
        delayed = mass(
            leaky_efficacy = 0.9, leaky_waning = dt -> exp(-dt / 10), delay_to_immunity = 4.0
        )
        @test _blocked_share(delayed) ≈ 0.9 * exp(-4 / 5) / 1.5 atol = 0.012
    end

    @testset "all_or_nothing_duration ends the protection of those it protects" begin
        # Each protected person draws a duration D once. They are protected when
        # exposed at T if D > T: P = 1 / (1 + 5/8) for D exponential with mean 8.
        ending = mass(leaky_efficacy = 1.0, all_or_nothing_duration = Exponential(8.0))
        @test _blocked_share(ending) ≈ 1 / (1 + 5 / 8) atol = 0.012
        # A fixed duration is the same for everyone: protected until day 6.
        fixed = mass(leaky_efficacy = 1.0, all_or_nothing_duration = 6.0)
        @test _blocked_share(fixed) ≈ 1 - exp(-6 / 5) atol = 0.012
        # It applies to the people the vaccine protects only.
        some = mass(
            leaky_efficacy = 1.0, all_or_nothing_efficacy = 0.5,
            all_or_nothing_duration = Exponential(8.0)
        )
        @test _blocked_share(some) ≈ 0.5 / (1 + 5 / 8) atol = 0.012
        # A duration of Inf is the default.
        @test _blocked_share(mass(leaky_efficacy = 1.0, all_or_nothing_duration = Inf)) == 1.0
        # A person's duration is drawn once and kept.
        ind = Individual(id = 1, parent_id = 0, infection_time = 10.0)
        EpiBranch._record_vaccination!(
            RingVaccination(leaky_efficacy = 1.0, all_or_nothing_duration = Uniform(5.0, 50.0)),
            ind, 0.0, StableRNG(3)
        )
        draw = ind.state[:vaccine_draw]
        @test 5.0 <= draw.duration <= 50.0
    end

    @testset "both waning keywords together" begin
        # E[x exp(-T/10) 1{D > T}] = x / (1 + 5/10 + 5/8).
        both = mass(
            leaky_efficacy = 0.9, leaky_waning = dt -> exp(-dt / 10),
            all_or_nothing_duration = Exponential(8.0)
        )
        @test _blocked_share(both) ≈ 0.9 / (1 + 5 / 10 + 5 / 8) atol = 0.012
    end

    @testset "a count-level campaign refuses a protection that ends" begin
        err = try
            EpiBranch._campaign(
                CapacityConstrained(
                    GroupVaccination(
                        leaky_efficacy = 1.0, group_key = :type,
                        all_or_nothing_duration = Exponential(8.0)
                    );
                    budget_per_period = 10.0
                ),
                (0.0, Inf), nothing
            )
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("all_or_nothing_duration", err.msg)
    end
end

@testset "The hooks of an effect" begin
    @testset "the built-in effect draws and blocks through the same hooks" begin
        effect = VaccineEffect(
            leaky_efficacy = 0.8, leaky_waning = dt -> exp(-dt / 10),
            all_or_nothing_duration = 20.0, delay_to_immunity = 5.0,
            disease_efficacy = (died = 0.5,)
        )
        draw = EpiBranch.draw_protection(effect, StableRNG(1), nothing)
        @test EpiBranch.immunity_delay(effect, draw) == 5.0
        @test EpiBranch.disease_protection(effect, draw) == (died = 0.5,)
        # Nothing is blocked before the dose develops or after protection ends.
        @test EpiBranch.blocked_probability(effect, draw, -1.0) == 0.0
        @test EpiBranch.blocked_probability(effect, draw, 4.9) == 0.0
        @test EpiBranch.blocked_probability(effect, draw, 5.0) ≈ 0.8
        @test EpiBranch.blocked_probability(effect, draw, 15.0) ≈ 0.8 * exp(-1)
        @test EpiBranch.blocked_probability(effect, draw, 25.0) == 0.0
        @test EpiBranch.blocked_probability(effect, draw, 26.0) == 0.0
    end

    @testset "defaults of the optional hooks" begin
        bare = _TestBareEffect(0.5)
        @test EpiBranch.immunity_delay(bare, 0.5) == 0.0
        @test EpiBranch.disease_protection(bare, 0.5) == (;)
        @test EpiBranch.dose_label(bare) === :default
    end

    @testset "an effect of one's own acts through a vaccination" begin
        v = _TestCampaignVaccination(_TestBareEffect(0.6), 0.0)
        contact = Individual(id = 2, parent_id = 1, infection_time = 10.0)
        EpiBranch._record_vaccination!(v, contact, 2.0, StableRNG(1))
        @test is_vaccinated(contact)
        @test immunity_time(contact) == 2.0
        # Not a built-in effect, so there is no per-person leaky efficacy to read.
        @test vaccine_efficacy(contact) === nothing
        risk = EpiBranch.competing_risk(v, Individual(id = 1), contact, nothing)
        # The hook reads the exposure's time since the dose: 10 - 2 = 8 days.
        @test risk.block_probability(StableRNG(1), nothing, contact, nothing) == 0.6
        contact.infection_time = 4.0
        @test risk.block_probability(StableRNG(1), nothing, contact, nothing) == 0.0

        @test _blocked_share(MassVaccination(effect = _TestBareEffect(0.6), eligibility_time = 0.0)) ≈
            0.6 * exp(-3 / 5) atol = 0.012
    end

    @testset "a custom effect without a likelihood method says so" begin
        host = EpiBranch.LayerHost(1, 0.0, (; immunity_time = 3.0))
        err = try
            EpiBranch.susceptibility_components(_TestBareEffect(0.6), host)
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("susceptibility_components", err.msg)
    end

    @testset "a titre effect: each person decays from their own peak" begin
        effect = _TitreEffect(LogNormal(0.0, 0.8), 6.0, 1.0)
        # P(blocked) for an exposure at an exponential time with mean 10,
        # averaged over the peaks, by quadrature.
        expected = EpiBranch.quadgk(
            x -> pdf(effect.peak, x) * EpiBranch.quadgk(
                t -> exp(-t / 10) / 10 * _titre_protection(effect, x, t), 0.0, 400.0
            )[1],
            0.0, Inf
        )[1]
        share = _blocked_share(
            MassVaccination(effect = effect, eligibility_time = 0.0); generation = 10.0
        )
        @test share ≈ expected atol = 0.012
        # Each person keeps their own peak.
        state = simulate(
            ModelSpec(
                BranchingProcess(Poisson(2.0), Exponential(5.0));
                interventions = [MassVaccination(effect = effect, eligibility_time = 0.0)]
            );
            n_initial = 100, rng = StableRNG(2), stopping_rules = [MaxGenerations(1)]
        )
        @test length(unique(ind.state[:vaccine_draw] for ind in individuals(state) if ind.parent_id == 0)) > 50
    end
end

@testset "A titre effect through simulate and loglikelihood" begin
    clinical = clinical_presentation(incubation_period = Dirac(0.0))
    ct = ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.0), FlagOnly())
    progression = [Transition(:recovered; delay = 40.0, terminal = true)]
    effect = _TitreEffect(LogNormal(1.0, 0.5), 10.0, 1.0)
    process = HouseholdProcess(fill(6, 300), Exponential(10.0))
    m = ModelSpec(
        process; progression, attributes = clinical,
        interventions = [ct, RingVaccination(effect = effect)]
    )
    state = simulate(m; rng = StableRNG(11))
    @test count(is_vaccinated, individuals(state)) > 0
    data = household_infections(state, m)
    explicit = pairwise_surv_loglik(
        process.kernel, data; external_hazard = EpiBranch._external_hazard(process),
        susceptibility = effect
    )
    @test loglikelihood(data, m) ≈ explicit
    @test isfinite(loglikelihood(data, m))

    # The likelihood is higher at the simulated protection than with none.
    weak = _TitreEffect(LogNormal(-20.0, 0.5), 10.0, 1.0)
    unprotected = ModelSpec(
        process; progression, attributes = clinical,
        interventions = [ct, RingVaccination(effect = weak)]
    )
    @test loglikelihood(data, m) > loglikelihood(data, unprotected)
end


@testset "disease_efficacy names the states of the progression" begin
    clinical = clinical_presentation(incubation_period = LogNormal(1.0, 0.2), prob_asymptomatic = 0.0)
    mass(; kw...) = MassVaccination(; leaky_efficacy = 0.0, eligibility_time = 0.0, kw...)
    function cases(vaccine, progression; n = 60)
        model = ModelSpec(
            BranchingProcess(Poisson(2.0), Exponential(5.0));
            interventions = [vaccine], attributes = clinical, progression = progression
        )
        states = simulate(model, n; max_cases = 60, rng = StableRNG(21))
        return [i for s in states for i in individuals(s) if is_infected(i)]
    end
    share(cases, flag) = count(i -> get(i.state, flag, false), cases) / length(cases)

    @testset "each rung lowers the probability of the transition into its state" begin
        # Hospitalisation (:admitted), Death (:died), Reporting (:reported) and a
        # Transition to a state of one's own each read their state's entry, and no
        # step reads the vaccine.
        steps = (
            (:admitted, Hospitalisation(delay = 1.0, probability = 0.8), :admitted),
            (:died, Death(delay = 1.0, probability = 0.8), :died),
            (:reported, Reporting(delay = 1.0, probability = 0.8), :reported),
            (:visited, Transition(:visited; delay = 1.0, probability = 0.8), :visited),
        )
        for (state, step, flag) in steps
            unvaccinated = cases(mass(), [step])
            @test share(unvaccinated, flag) ≈ 0.8 atol = 0.05
            vaccinated = cases(mass(disease_efficacy = NamedTuple{(state,)}((0.5,))), [step])
            @test share(vaccinated, flag) ≈ 0.4 atol = 0.05
            # A rung for another state leaves this one alone.
            elsewhere = cases(mass(disease_efficacy = (other = 0.5,)), [step])
            @test share(elsewhere, flag) ≈ 0.8 atol = 0.05
        end
    end

    @testset "a ladder lowers each of its states" begin
        progression = [
            Hospitalisation(delay = 1.0, probability = 0.8),
            Death(delay = 2.0, probability = 0.5),
        ]
        ladder = (admitted = 0.5, died = 0.9)
        cs = cases(mass(disease_efficacy = ladder), progression; n = 200)
        @test share(cs, :admitted) ≈ 0.8 * 0.5 atol = 0.04
        died(i) = get(i.state, :outcome, nothing) === :died || get(i.state, :died, false)
        @test count(died, cs) / length(cs) ≈ 0.5 * 0.1 atol = 0.03
    end

    @testset "the protection is the vaccine's, drawn once per person" begin
        v = mass(disease_efficacy = (admitted = Beta(2, 2), died = (rng, ind) -> 0.3))
        ind = Individual(id = 1, infection_time = 0.0)
        EpiBranch._record_vaccination!(v, ind, 0.0, StableRNG(4))
        @test 0 < disease_efficacy(ind, :admitted) < 1
        @test disease_efficacy(ind, :died) == 0.3
        @test disease_efficacy(ind, :reported) == 0.0
        @test disease_efficacy(Individual(id = 2), :died) == 0.0
    end

    @testset "a dose whose immunity comes after the step starts gives no protection" begin
        step = Hospitalisation(delay = 1.0, probability = 0.8)
        late = cases(mass(disease_efficacy = (admitted = 1.0,), delay_to_immunity = 1.0e6), [step])
        @test share(late, :admitted) ≈ 0.8 atol = 0.05
        prompt = cases(mass(disease_efficacy = (admitted = 1.0,)), [step])
        @test share(prompt, :admitted) == 0.0
    end

    @testset "a person the vaccine does not protect has no protection against disease" begin
        step = Hospitalisation(delay = 1.0, probability = 0.8)
        v = mass(disease_efficacy = (admitted = 1.0,), all_or_nothing_efficacy = 0.5)
        @test share(cases(v, [step]; n = 100), :admitted) ≈ 0.8 * 0.5 atol = 0.05
    end

    @testset "disease_efficacy does not change transmission" begin
        step = Hospitalisation(delay = 1.0, probability = 0.8)
        run(v) = [
            s.cumulative_cases for s in simulate(
                    ModelSpec(
                        BranchingProcess(Poisson(2.0), Exponential(5.0));
                        interventions = [v], attributes = clinical, progression = [step]
                    ), 30; max_cases = 100, rng = StableRNG(5)
                )
        ]
        @test run(mass(disease_efficacy = (admitted = 1.0,))) == run(mass())
    end

    @testset "the gate lowers the probability only for the state and time it covers" begin
        ind = Individual(id = 1, infection_time = 0.0)
        EpiBranch._record_vaccination!(
            mass(disease_efficacy = (admitted = 0.5,)), ind, 0.0, StableRNG(1)
        )
        @test EpiBranch._gated(0.8, ind, :admitted, 5.0)(StableRNG(1), ind) ≈ 0.4
        @test EpiBranch._gated(0.8, ind, :died, 5.0) == 0.8
        @test EpiBranch._gated(0.8, ind, :admitted, -1.0) == 0.8
        @test EpiBranch._gated(nothing, ind, :admitted, 5.0)(StableRNG(1), ind) ≈ 0.5
        @test EpiBranch._gated(0.8, Individual(id = 2), :admitted, 5.0) == 0.8
    end

    @testset "the progression likelihood scores the lowered probability" begin
        delay = LogNormal(1.0, 0.3)
        spec = ModelSpec(
            BranchingProcess(Poisson(1.5), Exponential(5.0));
            interventions = [mass(disease_efficacy = (reported = 0.5,), all_or_nothing_efficacy = 0.5)],
            progression = [Reporting(delay = delay, probability = 0.7), Recovery(delay = Exponential(3.0))],
            attributes = clinical
        )
        state = simulate(spec; max_cases = 200, rng = StableRNG(8))
        expected = 0.0
        for ind in individuals(state)
            get(ind.state, :infected, false) || continue
            isfinite(onset_time(ind)) || continue
            p = 0.7 * (1 - disease_efficacy(ind, :reported))
            elapsed = ind.state[:recovery_candidate_time] - onset_time(ind)
            expected += if ind.state[:reported]
                log(p) + logpdf(delay, ind.state[:reporting_time] - onset_time(ind))
            else
                log1p(-p)
            end
            expected += logpdf(Exponential(3.0), elapsed)
        end
        @test any(i -> disease_efficacy(i, :reported) > 0, individuals(state))
        @test progression_loglik(spec, state) ≈ expected
    end
end

@testset "Vaccine effect on symptoms" begin
    function run_cases(vaccine; n = 20)
        model = ModelSpec(
            BranchingProcess(Poisson(2.0), Exponential(5.0));
            interventions = [
                vaccine,
                Isolation(delay = Dirac(1.0), duration = Inf),
            ],
            attributes = clinical_presentation(
                incubation_period = LogNormal(1.5, 0.3), prob_asymptomatic = 0.0
            )
        )
        states = simulate(model, n; max_cases = 60, rng = StableRNG(7))
        return [i for s in states for i in individuals(s) if is_infected(i)]
    end
    mass(; kw...) = MassVaccination(; leaky_efficacy = 0.0, eligibility_time = 0.0, kw...)

    @testset "A dose that prevents symptoms leaves its cases asymptomatic" begin
        cases = run_cases(mass(disease_efficacy = (symptomatic = 1.0,)))
        @test !isempty(cases)
        @test all(is_asymptomatic, cases)
        @test all(i -> isnan(onset_time(i)), cases)
        @test !any(is_isolated, cases)
        @test all(i -> disease_efficacy(i, :symptomatic) == 1.0, cases)
    end

    @testset "A dose without the effect leaves symptoms alone" begin
        cases = run_cases(mass())
        @test !any(is_asymptomatic, cases)
        @test all(i -> isfinite(onset_time(i)), cases)
        @test any(is_isolated, cases)
    end

    @testset "A dose that takes effect after onset does not apply" begin
        cases = run_cases(mass(disease_efficacy = (symptomatic = 1.0,), delay_to_immunity = 1000.0))
        @test !any(is_asymptomatic, cases)
        @test all(i -> isfinite(onset_time(i)), cases)
    end

    @testset "A ring dose given after the contact's record was built applies" begin
        ct = ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.0), Quarantine(duration = 7.0))
        model = ModelSpec(
            BranchingProcess(Poisson(2.0), Exponential(5.0));
            interventions = [ct, RingVaccination(leaky_efficacy = 0.0, disease_efficacy = (symptomatic = 1.0,))],
            attributes = clinical_presentation(incubation_period = LogNormal(1.5, 0.3))
        )
        states = simulate(model, 20; max_cases = 60, rng = StableRNG(5))
        cases = [i for s in states for i in individuals(s) if is_infected(i)]
        # A dose given after the incubation period has run its course comes
        # too late to prevent symptoms.
        in_time(i) = is_vaccinated(i) &&
            immunity_time(i) <= i.infection_time + i.state[:incubation_period]
        protected = filter(in_time, cases)
        @test !isempty(protected)
        @test all(is_asymptomatic, protected)
        @test all(i -> isnan(onset_time(i)), protected)
        @test !any(is_asymptomatic, filter(!in_time, cases))
    end

    @testset "A partial effect removes a share of symptomatic cases" begin
        cases = run_cases(mass(disease_efficacy = (symptomatic = 0.5,)); n = 100)
        share = count(is_asymptomatic, cases) / length(cases)
        @test 0.4 < share < 0.6
    end
end


@testset "A ring dose moved to an earlier trace evaluates its delays for that trace" begin
    by_tracer(rng, ind) = ind.state[:traced_by] == 1 ? 10.0 : 1.0
    model = ModelSpec(
        HouseholdProcess([3], Exponential(0.001));
        attributes = [clinical_presentation(incubation_period = 0.0)],
        progression = [Transition(:recovered; from = :infection, delay = 50.0, terminal = true)],
        interventions = [
            Isolation(; delay = (rng, ind) -> ind.id == 1 ? 20.0 : 2.0, duration = Inf),
            ContactTracing(;
                probability = 1.0, delay = 0.0, eligibility = OnIsolation(),
                action = RecordOnly(), depth = 1
            ),
            RingVaccination(;
                leaky_efficacy = 0.0, dose_delay = by_tracer, delay_to_immunity = by_tracer
            ),
        ],
    )
    p = individuals(simulate(model; rng = StableRNG(1)))[2].state
    @test p[:traced_by] == 3
    @test p[:vaccination_time] ≈ p[:trace_time] + 1.0
    @test p[:immunity_time] - p[:vaccination_time] ≈ 1.0
end

@testset "A ring dose is not moved later by a longer delay for an earlier trace" begin
    by_tracer(rng, ind) = ind.state[:traced_by] == 1 ? 1.0 : 30.0
    model = ModelSpec(
        HouseholdProcess([3], Exponential(0.001));
        attributes = [clinical_presentation(incubation_period = 0.0)],
        progression = [Transition(:recovered; from = :infection, delay = 50.0, terminal = true)],
        interventions = [
            Isolation(; delay = (rng, ind) -> ind.id == 1 ? 20.0 : 2.0, duration = Inf),
            ContactTracing(;
                probability = 1.0, delay = 0.0, eligibility = OnIsolation(),
                action = RecordOnly(), depth = 1
            ),
            RingVaccination(; leaky_efficacy = 0.0, dose_delay = by_tracer),
        ],
    )
    p = individuals(simulate(model; rng = StableRNG(1)))[2].state
    @test p[:traced_by] == 3
    @test p[:vaccination_time] < p[:trace_time] + 30.0
end


@testset "A protected-only dose finishes where a case stays infectious for ever" begin
    # With no progression a case never recovers and its contacts keep coming.
    # A dose of `all_or_nothing_efficacy = e, leaky_efficacy = 1` composes a
    # block that is certain and constant for a protected person. It ends the
    # contacts of the pair and the run finishes.
    model = ModelSpec(
        HouseholdProcess(fill(6, 100), Exponential(0.5));
        attributes = clinical_presentation(incubation_period = Dirac(1.0)),
        interventions = [
            ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.0), Quarantine(duration = 7.0)),
            RingVaccination(all_or_nothing_efficacy = 0.5, leaky_efficacy = 1.0),
        ]
    )
    state = simulate(model; rng = StableRNG(1))
    @test count(is_infected, individuals(state)) <= 600
    @test count(is_vaccinated, individuals(state)) > 0
end

@testset "The effect on infectiousness in simulation" begin
    mass(; kw...) = MassVaccination(; eligibility_time = 0.0, kw...)
    only_onward(; kw...) = mass(; leaky_efficacy = 0.0, kw...)

    @testset "each onward transmission of a vaccinated case is blocked with the given probability" begin
        @test _blocked_share(only_onward()) ≈ 0.0 atol = 0.0
        @test _blocked_share(only_onward(infectiousness_efficacy = 1.0)) ≈ 1.0 atol = 0.0
        @test _blocked_share(only_onward(infectiousness_efficacy = 0.4)) ≈ 0.4 atol = 0.012
        # It applies to every vaccinated case, including those the vaccine did
        # not protect against infection.
        @test _blocked_share(
            only_onward(infectiousness_efficacy = 0.5, all_or_nothing_efficacy = 0.4)
        ) ≈ 0.5 atol = 0.012
        @test _blocked_share(
            only_onward(infectiousness_efficacy = 0.5, all_or_nothing_efficacy = 0.0)
        ) ≈ 0.5 atol = 0.012
    end

    @testset "a distribution is drawn once per person" begin
        law = Beta(2, 3)
        @test _blocked_share(only_onward(infectiousness_efficacy = law)) ≈ mean(law) atol = 0.012
        state = simulate(
            ModelSpec(
                BranchingProcess(Poisson(2.0), Exponential(5.0));
                interventions = [only_onward(infectiousness_efficacy = law)]
            );
            n_initial = 200, rng = StableRNG(2), stopping_rules = [MaxGenerations(1)]
        )
        draws = [ind.state[:vaccine_draw].infectious for ind in individuals(state) if ind.parent_id == 0]
        @test length(unique(draws)) > 100
        @test all(0 .<= draws .<= 1)
    end

    @testset "leaky_waning and a delay apply as to infection, and all_or_nothing_duration does not end it" begin
        waned = only_onward(infectiousness_efficacy = 0.9, leaky_waning = dt -> exp(-dt / 10))
        @test _blocked_share(waned) ≈ 0.9 / 1.5 atol = 0.012
        delayed = only_onward(
            infectiousness_efficacy = 0.9, leaky_waning = dt -> exp(-dt / 10),
            delay_to_immunity = 4.0
        )
        @test _blocked_share(delayed) ≈ 0.9 * exp(-4 / 5) / 1.5 atol = 0.012
        fixed = only_onward(infectiousness_efficacy = 1.0, all_or_nothing_duration = 6.0)
        @test _blocked_share(fixed) ≈ 1.0 atol = 0.0
    end

    @testset "it acts with the effect on infection, each blocking independently" begin
        # The index case's onward transmission and the contact's own exposure
        # are two blocks: 1 - (1 - 0.4)(1 - 0.3).
        both = mass(leaky_efficacy = 0.3, infectiousness_efficacy = 0.4)
        @test _blocked_share(both) ≈ 1 - 0.6 * 0.7 atol = 0.012
        # With a share protected, each person is protected or not on their own.
        shared = mass(
            leaky_efficacy = 0.3, infectiousness_efficacy = 0.4, all_or_nothing_efficacy = 0.5
        )
        @test _blocked_share(shared) ≈ 1 - (1 - 0.4) * (1 - 0.5 * 0.3) atol = 0.012
    end

    @testset "the effects are correlated only through whether the vaccine protects a person" begin
        v = mass(
            leaky_efficacy = Beta(2, 2), infectiousness_efficacy = Beta(2, 2),
            disease_efficacy = (died = Beta(2, 2),), all_or_nothing_efficacy = 0.5
        )
        effect = EpiBranch.vaccine_effect(v)
        draws = [
            EpiBranch.draw_protection(effect, StableRNG(i), Individual(id = i))
                for i in 1:2000
        ]
        protected = [d.protected for d in draws]
        @test 0.45 < mean(protected) < 0.55
        # Protection against infection and disease act together or not at all;
        # infectiousness protection applies to every vaccinated person.
        for d in draws
            infection = EpiBranch.blocked_probability(effect, d, 1.0)
            onward = EpiBranch.blocked_onward_probability(effect, d, 1.0)
            disease = EpiBranch.disease_protection(effect, d).died
            @test (infection > 0) == (disease > 0) == d.protected
            @test onward > 0
        end
        # Given protection, each has its own value, so they are not tied together.
        kept = filter(d -> d.protected, draws)
        @test abs(cor([d.leaky for d in kept], [d.infectious for d in kept])) < 0.1
        @test abs(cor([d.leaky for d in kept], [d.disease.died for d in kept])) < 0.1
    end

    @testset "the effect on infectiousness leaves the vaccinated person's own infection alone" begin
        # Vaccinating the contacts, whose infectiousness is cut, changes who is
        # infected only through who they would infect: with every case vaccinated
        # from the start, the offspring of each fall by the share blocked.
        function mean_offspring(infectiousness_efficacy)
            state = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(2.0), Exponential(5.0));
                    interventions = [
                        only_onward(infectiousness_efficacy = infectiousness_efficacy),
                    ]
                );
                n_initial = 4000, rng = StableRNG(3), stopping_rules = [MaxGenerations(1)]
            )
            return (state.cumulative_cases - 4000) / 4000
        end
        @test mean_offspring(0.0) ≈ 2.0 atol = 0.08
        @test mean_offspring(0.5) ≈ 1.0 atol = 0.06
    end

    @testset "a count-level campaign and the closed form refuse it" begin
        with_onward = MassVaccination(
            leaky_efficacy = 0.5, infectiousness_efficacy = 0.5, eligibility_time = -1.0
        )
        @test_throws ArgumentError EpiBranch._mass_vaccination_block(with_onward)
        @test EpiBranch._mass_vaccination_block(
            MassVaccination(leaky_efficacy = 0.5, eligibility_time = -1.0)
        ) == 0.5
        group = CapacityConstrained(
            GroupVaccination(leaky_efficacy = 0.5, infectiousness_efficacy = 0.5);
            budget_per_period = 10.0
        )
        @test_throws ArgumentError EpiBranch._campaign(group, (0.0, Inf), nothing)
    end

    @testset "the old keyword names its replacement" begin
        err = try
            RingVaccination(leaky_efficacy = 0.5, onward_efficacy = 0.3)
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("infectiousness_efficacy", err.msg)
        @test_throws ArgumentError VaccineEffect(leaky_efficacy = 0.5, infectiousness_efficacy = 1.2)
        @test_throws ArgumentError VaccineEffect(leaky_efficacy = 0.5, onward_efficacy = 0.3)
    end

    @testset "a titre drives infection, infectiousness and disease, each through its own dose-response" begin
        effect = _TitreEffect(
            LogNormal(0.5, 0.6), 8.0, 1.0; onward = 3.0, disease = (died = 0.5, admitted = 4.0)
        )
        draws = [rand(StableRNG(i), effect.peak) for i in 1:500]
        for peak in draws
            @test EpiBranch.blocked_probability(effect, peak, 0.0) ≈ peak / (peak + 1.0)
            @test EpiBranch.blocked_onward_probability(effect, peak, 0.0) ≈ peak / (peak + 3.0)
            dp = EpiBranch.disease_protection(effect, peak)
            @test dp.died ≈ peak / (peak + 0.5)
            @test dp.admitted ≈ peak / (peak + 4.0)
        end
        # One person's titre drives all three: a higher peak raises each.
        lo, hi = extrema(draws)
        @test EpiBranch.blocked_probability(effect, lo, 5.0) < EpiBranch.blocked_probability(effect, hi, 5.0)
        @test EpiBranch.blocked_onward_probability(effect, lo, 5.0) <
            EpiBranch.blocked_onward_probability(effect, hi, 5.0)
        @test EpiBranch.disease_protection(effect, lo).died < EpiBranch.disease_protection(effect, hi).died
        # An effect with no onward response blocks nothing onward.
        plain = _TitreEffect(LogNormal(0.5, 0.6), 8.0, 1.0)
        @test EpiBranch.blocked_onward_probability(plain, 2.0, 1.0) == 0.0
        @test EpiBranch.disease_protection(plain, 2.0) == (;)

        # Through the engine, the share of onward transmissions blocked is the
        # titre's dose-response averaged over the peaks and the generation time.
        onward_only = _TitreEffect(LogNormal(0.5, 0.6), 8.0, Inf; onward = 3.0)
        expected = EpiBranch.quadgk(
            x -> pdf(onward_only.peak, x) * EpiBranch.quadgk(
                t -> exp(-t / 5) / 5 * EpiBranch.blocked_onward_probability(onward_only, x, t),
                0.0, 400.0
            )[1],
            0.0, Inf
        )[1]
        share = _blocked_share(MassVaccination(effect = onward_only, eligibility_time = 0.0))
        @test share ≈ expected atol = 0.012

        # The infection and disease responses act through the engine on the same draw.
        ind = Individual(id = 1, infection_time = 0.0)
        v = MassVaccination(effect = effect, eligibility_time = 0.0)
        EpiBranch._record_vaccination!(v, ind, 0.0, StableRNG(9))
        peak = ind.state[:vaccine_draw]
        @test disease_efficacy(ind, :died) ≈ peak / (peak + 0.5)
        @test disease_efficacy(ind, :admitted) ≈ peak / (peak + 4.0)
    end
end
