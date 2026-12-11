# A vaccination defined outside the package, taking part in the shared
# vaccination machinery only by holding a `VaccineEffect`.
struct _TestCampaignVaccination{V <: VaccineEffect} <: AbstractVaccination
    effect::V
    campaign_time::Float64
end

EpiBranch.vaccine_effect(v::_TestCampaignVaccination) = v.effect
EpiBranch.time_aware(::_TestCampaignVaccination) = false
EpiBranch.resolves_under_capacity(::_TestCampaignVaccination) = false
EpiBranch.discovers_actions(::_TestCampaignVaccination) = true

# An `AbstractEffectMode` defined outside the package: deterministic
# instead of `LeakyMode`'s identity, exercising the two public hooks a new mode
# needs.
struct _TestThresholdMode <: AbstractEffectMode
    threshold::Float64
end
EpiBranch.realised_efficacy(mode::_TestThresholdMode, eff, rng) =
    eff >= mode.threshold ? 1.0 : 0.0
function EpiBranch.intervention_actions(v::_TestCampaignVaccination, state, candidates)
    return [EpiBranch.dose_action(v, ind, v.campaign_time) for ind in candidates]
end

# A third effect mode defined outside the package: a Bernoulli draw of full
# protection, with a block that never fades and so unable to combine with
# `waning`. Used below to check that `VaccineEffect` rejects the combination
# through the `supports_waning` trait.
struct _TestBlockedMode <: AbstractEffectMode end
EpiBranch.supports_waning(::_TestBlockedMode) = false
EpiBranch.realised_efficacy(::_TestBlockedMode, eff, rng) =
    float(rand(rng, Bernoulli(eff)))

@testset "VaccineEffect" begin
    @testset "Waning is shared by built-in and custom vaccinations" begin
        decay = dt -> exp(-dt / 30)
        effect = VaccineEffect(per_exposure_efficacy = 0.8, waning = decay)
        custom = _TestCampaignVaccination(effect, 0.0)
        @test EpiBranch.waning(custom) === decay
        for v in (
                RingVaccination(per_exposure_efficacy = 0.8, waning = decay),
                GroupVaccination(per_exposure_efficacy = 0.8, waning = decay),
                MassVaccination(per_exposure_efficacy = 0.8, waning = decay, eligibility_time = 0.0),
            )
            @test EpiBranch.vaccine_effect(v).waning === decay
            @test EpiBranch.waning(v) === v.waning === decay
        end
    end

    @testset "Keyword constructors build the shared effect" begin
        rv = RingVaccination(
            per_exposure_efficacy = 0.7, delay_to_immunity = 14.0,
            severity_efficacy = 0.3, mode = _TestThresholdMode(0.5), dose_label = :prime,
            coverage = 0.9, dose_delay = 2.0
        )
        effect = EpiBranch.vaccine_effect(rv)
        @test effect isa VaccineEffect
        @test effect.per_exposure_efficacy == 0.7
        @test effect.delay_to_immunity === 14.0
        @test EpiBranch.delay_to_immunity(rv) === 14.0
        @test effect.severity_efficacy == 0.3
        @test effect.mode isa _TestThresholdMode
        @test effect.dose_label === :prime
        @test rv.dose_delay === 2.0

        # A distribution or a function is held as given, for the draw made when
        # the dose is recorded.
        vary = RingVaccination(
            per_exposure_efficacy = Beta(2, 2), delay_to_immunity = Uniform(7.0, 21.0),
            severity_efficacy = (rng, ind) -> 0.4
        )
        @test vary.per_exposure_efficacy == Beta(2, 2)
        @test EpiBranch.delay_to_immunity(vary) == Uniform(7.0, 21.0)
        @test EpiBranch.severity_efficacy(vary)(nothing, nothing) == 0.4

        mv = MassVaccination(per_exposure_efficacy = Beta(2, 2), eligibility_time = 5.0)
        @test EpiBranch.vaccine_effect(mv) == VaccineEffect(per_exposure_efficacy = Beta(2, 2))
        gv = GroupVaccination(per_exposure_efficacy = 0.6, delay_to_immunity = 3.0)
        @test EpiBranch.vaccine_effect(gv) ==
            VaccineEffect(per_exposure_efficacy = 0.6, delay_to_immunity = 3.0)
    end

    @testset "Effect parameters read as properties of every vaccination" begin
        for v in (
                RingVaccination(per_exposure_efficacy = 0.8, severity_efficacy = 0.2),
                MassVaccination(
                    per_exposure_efficacy = 0.8, eligibility_time = 1.0,
                    severity_efficacy = 0.2
                ),
                GroupVaccination(per_exposure_efficacy = 0.8, severity_efficacy = 0.2),
            )
            @test v.per_exposure_efficacy == EpiBranch.per_exposure_efficacy(v) == 0.8
            @test v.severity_efficacy == EpiBranch.severity_efficacy(v) == 0.2
            @test v.delay_to_immunity == EpiBranch.delay_to_immunity(v) == 0.0
            @test v.mode === EpiBranch.effect_mode(v) === LeakyMode()
            @test v.dose_label === EpiBranch.dose_label(v) === :default
            @test issubset(fieldnames(VaccineEffect), propertynames(v))
            @test (@inferred (x -> x.per_exposure_efficacy)(v)) == 0.8
        end
    end

    @testset "A misspelt keyword names the vaccination and its keywords" begin
        @test_throws UndefKeywordError RingVaccination()
        @test_throws UndefKeywordError MassVaccination(per_exposure_efficacy = 0.5)
        typos = [
            () -> RingVaccination(per_exposure_efficacy = 0.5, dose_dely = 2.0),
            () -> RingVaccination(per_exposure_efficacy = 0.5, coverge = 0.5),
            () -> RingVaccination(per_exposure_efficacy = 0.5, requires_dse = :prime),
            () -> RingVaccination(per_exposure_efficacy = 0.5, eligibilty_window = 3.0),
            () -> MassVaccination(
                per_exposure_efficacy = 0.5, eligibility_time = 1.0,
                group_key = :community
            ),
            () -> GroupVaccination(per_exposure_efficacy = 0.5, eligibility_time = 1.0),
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
            @test occursin("`per_exposure_efficacy`", err.msg)
            @test !occursin("VaccineEffect", err.msg)
        end
    end

    @testset "show prints the constructor keywords" begin
        rv = RingVaccination(per_exposure_efficacy = 0.9, dose_label = :boost, requires_dose = :prime)
        @test repr(rv) ==
            "RingVaccination(per_exposure_efficacy = 0.9, severity_efficacy = 0.0, " *
            "symptom_efficacy = 0.0, delay_to_immunity = 0.0, waning = nothing, mode = LeakyMode(), take = 1, dose_label = :boost, " *
            "coverage = 1.0, dose_delay = 0.0, requires_dose = :prime, " *
            "eligibility_window = Inf, post_exposure_efficacy = 0.0, " *
            "onward_efficacy = 0.0)"
        # A distributional parameter prints where a scalar one did.
        @test occursin(
            "delay_to_immunity = Uniform",
            repr(
                MassVaccination(
                    per_exposure_efficacy = 0.5, eligibility_time = 1.0,
                    delay_to_immunity = Uniform(7.0, 21.0)
                )
            )
        )
        for v in (
                rv, MassVaccination(per_exposure_efficacy = 0.5, eligibility_time = 3.0),
                GroupVaccination(per_exposure_efficacy = 0.5, group_key = :community),
            )
            @test eval(Meta.parse(repr(v))) == v
        end
    end

    @testset "A user-defined vaccination inherits the shared machinery" begin
        v = _TestCampaignVaccination(
            VaccineEffect(
                per_exposure_efficacy = 1.0, severity_efficacy = 0.5,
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
        @test severity_efficacy(contact; dose_label = :campaign) == 0.5

        risk = EpiBranch.competing_risk(v, Individual(id = 1), contact, nothing)
        @test risk.event_time == 6.0
        @test risk.block_probability == 1.0

        # A ring dose can require the campaign dose once it is listed first.
        boost = RingVaccination(per_exposure_efficacy = 0.5, requires_dose = :campaign)
        @test EpiBranch._validate_dose_schedule([v, boost]) === nothing
        @test_throws ArgumentError EpiBranch._validate_dose_schedule([boost, v])

        # Fully effective immunity from day 0 blocks every exposure.
        model = ModelSpec(
            BranchingProcess(Poisson(3.0), Exponential(5.0));
            interventions = [_TestCampaignVaccination(VaccineEffect(per_exposure_efficacy = 1.0), 0.0)]
        )
        results = simulate(model, 20; max_cases = 100, rng = StableRNG(3))
        @test all(s -> s.cumulative_cases == 1, results)
    end

    @testset "A user-defined vaccination uses the public action protocol" begin
        v = _TestCampaignVaccination(VaccineEffect(per_exposure_efficacy = 0.7), 5.0)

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
            _TestCampaignVaccination(VaccineEffect(per_exposure_efficacy = 0.7), 5.0);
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

    @testset "take = e with per_exposure_efficacy = 1 is an all-or-nothing vaccine" begin
        # At response 1.0 every dose makes a responder: certain block from
        # immunity time on.
        full = RingVaccination(take = 1.0, per_exposure_efficacy = 1.0)
        responder = Individual(id = 2, parent_id = 1, infection_time = 10.0)
        EpiBranch._record_vaccination!(full, responder, 0.0, StableRNG(1))
        @test vaccine_efficacy(responder) == 1.0
        risk = EpiBranch.competing_risk(full, Individual(id = 1), responder, nothing)
        @test risk.block_probability == 1.0

        # At response 0.0 nobody responds: no risk is built at all, so a
        # non-responder is exposed exactly as an unvaccinated contact.
        none = RingVaccination(take = 0.0, per_exposure_efficacy = 1.0)
        non_responder = Individual(id = 3, parent_id = 1, infection_time = 10.0)
        EpiBranch._record_vaccination!(none, non_responder, 0.0, StableRNG(1))
        @test vaccine_efficacy(non_responder) == 0.0
        @test EpiBranch.competing_risk(none, Individual(id = 1), non_responder, nothing) ===
            nothing

        # At an intermediate response the stored value is always 0 or 1, and
        # responders occur with roughly that probability.
        half = RingVaccination(take = 0.5, per_exposure_efficacy = 1.0)
        draws = map(1:1000) do i
            contact = Individual(id = i, parent_id = 0, infection_time = 10.0)
            EpiBranch._record_vaccination!(half, contact, 0.0, StableRNG(i))
            vaccine_efficacy(contact)
        end
        @test all(x -> x == 0.0 || x == 1.0, draws)
        @test 0.4 < count(==(1.0), draws) / length(draws) < 0.6

        # The stored value is the sampled protection itself, whatever it is.
        leaky = RingVaccination(per_exposure_efficacy = 0.5, mode = LeakyMode())
        contact = Individual(id = 1, parent_id = 0, infection_time = 10.0)
        EpiBranch._record_vaccination!(leaky, contact, 0.0, StableRNG(1))
        @test vaccine_efficacy(contact) == 0.5
        # A leaky dose with waning, or with protection below 1, is not declared
        # standing: a later exposure could get a smaller block.
        @test !EpiBranch.standing_block(RingVaccination(per_exposure_efficacy = 0.9))
        @test !EpiBranch.standing_block(
            RingVaccination(take = 0.5, per_exposure_efficacy = 1.0, waning = dt -> exp(-dt / 30))
        )
        # Without waning, protection 1 is a certain, constant block for a responder.
        @test EpiBranch.standing_block(RingVaccination(per_exposure_efficacy = 1.0, mode = LeakyMode()))
        @test EpiBranch.standing_block(RingVaccination(take = 0.5, per_exposure_efficacy = 1.0))
    end

    @testset "A responder's protection with take = e wanes" begin
        decay = dt -> exp(-dt / 30)
        rv = RingVaccination(take = 0.5, per_exposure_efficacy = 1.0, waning = decay)
        # Read the block of a responder at day 40.
        draws = map(1:50) do i
            ind = Individual(id = i, parent_id = 1, infection_time = 40.0)
            EpiBranch._record_vaccination!(rv, ind, 0.0, StableRNG(i))
            ind
        end
        protected = filter(ind -> vaccine_efficacy(ind) == 1.0, draws)
        @test !isempty(protected)
        for ind in protected
            risk = EpiBranch.competing_risk(rv, Individual(id = 1), ind, nothing)
            @test risk.block_probability(StableRNG(1), nothing, ind, nothing) ≈ decay(40.0)
        end
    end

    @testset "A non-responder gets none of the dose's effects" begin
        rv = RingVaccination(
            per_exposure_efficacy = 0.5, severity_efficacy = 0.6, symptom_efficacy = 1.0,
            post_exposure_efficacy = 0.4, onward_efficacy = 0.3, take = 0.5
        )
        effects(ind) = (
            vaccine_efficacy(ind), severity_efficacy(ind),
            EpiBranch.symptom_efficacy(ind), EpiBranch._post_exposure_efficacy(rv, ind),
            EpiBranch._onward_efficacy(rv, ind),
        )
        outcomes = map(1:1000) do i
            ind = Individual(id = i, parent_id = 0, infection_time = 10.0)
            EpiBranch._record_vaccination!(rv, ind, 0.0, StableRNG(i))
            effects(ind)
        end
        @test all(o -> o == (0.5, 0.6, 1.0, 0.4, 0.3) || o == (0.0, 0.0, 0.0, 0.0, 0.0), outcomes)
        @test 0.45 < count(==((0.5, 0.6, 1.0, 0.4, 0.3)), outcomes) / length(outcomes) < 0.55

        # A dose recorded before the run is drawn the same way, for every effect.
        prior() = Individual(
            id = 1,
            state = Dict{Symbol, Any}(
                :vaccinated => true, :vaccination_time => -10.0,
                :vaccine_efficacy => 0.5, :severity_efficacy => 0.6,
            )
        )
        none = RingVaccination(
            per_exposure_efficacy = 0.5, severity_efficacy = 0.6, post_exposure_efficacy = 0.4,
            onward_efficacy = 0.3, take = 0.0
        )
        ind = prior()
        EpiBranch.initialise_individual!(none, ind, (; rng = StableRNG(1)))
        @test vaccine_efficacy(ind) == 0.0
        @test severity_efficacy(ind) == 0.0
        @test EpiBranch._post_exposure_efficacy(none, ind) == 0.0
        @test EpiBranch._onward_efficacy(none, ind) == 0.0
        all_respond = RingVaccination(
            per_exposure_efficacy = 0.5, severity_efficacy = 0.6, post_exposure_efficacy = 0.4,
            onward_efficacy = 0.3, take = 1.0
        )
        ind = prior()
        EpiBranch.initialise_individual!(all_respond, ind, (; rng = StableRNG(1)))
        @test vaccine_efficacy(ind) == 0.5
        @test severity_efficacy(ind) == 0.6
        @test EpiBranch._post_exposure_efficacy(all_respond, ind) == 0.4
    end

    @testset "Custom AbstractEffectMode defined outside the package" begin
        above = RingVaccination(per_exposure_efficacy = 0.6, mode = _TestThresholdMode(0.5))
        responder = Individual(id = 2, parent_id = 1, infection_time = 10.0)
        EpiBranch._record_vaccination!(above, responder, 0.0, StableRNG(1))
        @test vaccine_efficacy(responder) == 1.0

        below = RingVaccination(per_exposure_efficacy = 0.4, mode = _TestThresholdMode(0.5))
        non_responder = Individual(id = 3, parent_id = 1, infection_time = 10.0)
        EpiBranch._record_vaccination!(below, non_responder, 0.0, StableRNG(1))
        @test vaccine_efficacy(non_responder) == 0.0

        # A dose recorded before the run (via `attributes`) is re-realised too.
        prior = Individual(
            id = 1,
            state = Dict{Symbol, Any}(
                :vaccinated => true, :vaccination_time => -10.0, :vaccine_efficacy => 0.6
            )
        )
        EpiBranch.initialise_individual!(above, prior, (; rng = StableRNG(1)))
        @test vaccine_efficacy(prior) == 1.0
    end

    @testset "response is the share of vaccinated people who respond" begin
        @test_throws ArgumentError VaccineEffect(per_exposure_efficacy = 0.5, take = 1.2)
        @test_throws ArgumentError VaccineEffect(per_exposure_efficacy = 0.5, take = -0.1)
        @test VaccineEffect(per_exposure_efficacy = 0.5).take == 1
        @test EpiBranch.take(RingVaccination(per_exposure_efficacy = 0.5, take = 0.3)) == 0.3
        # waning acts on the responders' protection, so a mode that allows it
        # still does with `response < 1`.
        @test VaccineEffect(
            per_exposure_efficacy = 0.5, waning = dt -> exp(-dt / 30), take = 0.5
        ) isa VaccineEffect
        @test_throws ArgumentError VaccineEffect(
            per_exposure_efficacy = 0.5, waning = dt -> 1.0, mode = _TestBlockedMode(), take = 0.5
        )

        record(rv, seed) = begin
            contact = Individual(id = seed, parent_id = 0, infection_time = 10.0)
            EpiBranch._record_vaccination!(rv, contact, 0.0, StableRNG(seed))
            vaccine_efficacy(contact)
        end

        rv = RingVaccination(per_exposure_efficacy = 0.8, take = 0.6)
        draws = [record(rv, i) for i in 1:2000]
        @test all(x -> x == 0.0 || x == 0.8, draws)
        @test 0.55 < count(==(0.8), draws) / length(draws) < 0.65

        # With protection 1, only responders are protected.
        aon = RingVaccination(per_exposure_efficacy = 1.0, take = 0.6)
        draws = [record(aon, i) for i in 1:4000]
        @test all(x -> x == 0.0 || x == 1.0, draws)
        @test 0.57 < count(==(1.0), draws) / length(draws) < 0.63

        # A custom mode gets primary vaccine failure without code of its own.
        custom = RingVaccination(
            per_exposure_efficacy = 0.6, mode = _TestBlockedMode(), take = 0.5
        )
        draws = [record(custom, i) for i in 1:1000]
        # Unprotected: a non-responder, or a responder the mode leaves unprotected.
        @test 0.65 < count(==(0.0), draws) / length(draws) < 0.75

        # The limits: take = 1 is the mode alone, take = 0 protects nobody.
        for mode in (LeakyMode(), _TestThresholdMode(0.5))
            full = RingVaccination(per_exposure_efficacy = 0.8, mode = mode, take = 1)
            alone = RingVaccination(per_exposure_efficacy = 0.8, mode = mode)
            @test [record(full, i) for i in 1:50] == [record(alone, i) for i in 1:50]
            none = RingVaccination(per_exposure_efficacy = 0.8, mode = mode, take = 0)
            @test all(i -> record(none, i) == 0.0, 1:50)
        end

        prior(eff) = Individual(
            id = 1,
            state = Dict{Symbol, Any}(
                :vaccinated => true, :vaccination_time => -10.0,
                :vaccine_efficacy => eff
            )
        )
        rv = RingVaccination(per_exposure_efficacy = 1.0, take = 0.5)
        prior_draws = map(1:1000) do i
            ind = prior(1.0)
            EpiBranch.initialise_individual!(rv, ind, (; rng = StableRNG(i)))
            vaccine_efficacy(ind)
        end
        @test all(x -> x == 0.0 || x == 1.0, prior_draws)
        @test 0.4 < count(==(1.0), prior_draws) / length(prior_draws) < 0.6
        for (response, expected) in ((1.0, 0.8), (0.0, 0.0))
            rv = RingVaccination(per_exposure_efficacy = 0.8, take = response)
            ind = prior(0.8)
            EpiBranch.initialise_individual!(rv, ind, (; rng = StableRNG(1)))
            @test vaccine_efficacy(ind) == expected
        end
        ind = prior(0.0)
        EpiBranch.initialise_individual!(rv, ind, (; rng = StableRNG(1)))
        @test vaccine_efficacy(ind) == 0.0

        # Two vaccinations with the same label draw the response for a prior
        # dose once. The share of responders is therefore r.
        rv1 = RingVaccination(per_exposure_efficacy = 1.0, take = 0.5)
        rv2 = RingVaccination(per_exposure_efficacy = 1.0, take = 0.5)
        twice = map(1:2000) do i
            ind = prior(1.0)
            st = (; rng = StableRNG(i))
            EpiBranch.initialise_individual!(rv1, ind, st)
            EpiBranch.initialise_individual!(rv2, ind, st)
            vaccine_efficacy(ind)
        end
        @test 0.45 < count(==(1.0), twice) / length(twice) < 0.55
    end

    @testset "waning has no meaning with a mode that blocks for good" begin
        decay = dt -> exp(-dt / 30)
        @test_throws ArgumentError VaccineEffect(
            per_exposure_efficacy = 0.5, waning = decay, mode = _TestBlockedMode()
        )
        @test_throws ArgumentError RingVaccination(
            per_exposure_efficacy = 0.5, waning = decay, mode = _TestBlockedMode()
        )
        # Either on its own is fine, and so is waning with `response < 1`.
        @test VaccineEffect(per_exposure_efficacy = 0.5, waning = decay, mode = LeakyMode()) isa
            VaccineEffect
        @test VaccineEffect(take = 0.5, per_exposure_efficacy = 1.0) isa VaccineEffect
        @test VaccineEffect(take = 0.5, per_exposure_efficacy = 1.0, waning = decay) isa
            VaccineEffect
    end

    @testset "supports_waning is dispatched, not matched against a mode by type" begin
        @test EpiBranch.supports_waning(LeakyMode())
        decay = dt -> exp(-dt / 30)
        # A third-party mode rejects `waning` the same way, by declaring
        # itself through the trait rather than requiring a core-level edit.
        @test_throws ArgumentError VaccineEffect(
            per_exposure_efficacy = 0.5, waning = decay, mode = _TestBlockedMode()
        )
        @test VaccineEffect(per_exposure_efficacy = 0.5, mode = _TestBlockedMode()) isa VaccineEffect

        # The trait reaches the race too: a mode that disallows waning composes
        # a block that is certain for good, which is what `standing_block`
        # reports, rather than the race naming a mode by type.
        blocked = RingVaccination(per_exposure_efficacy = 0.5, mode = _TestBlockedMode())
        @test EpiBranch.standing_block(blocked)
        @test EpiBranch.standing_block(RingVaccination(take = 1.0, per_exposure_efficacy = 1.0))
        @test !EpiBranch.standing_block(RingVaccination(per_exposure_efficacy = 0.9))

        # The likelihood needs each mode's own decomposition, so a mode that
        # has not given one says so rather than raising a `MethodError` from
        # inside the mixture.
        @test_throws ArgumentError EpiBranch._dose_components(
            _TestBlockedMode(), 0.5, nothing, 0.0
        )
    end

    @testset "Branching process: leaky and all-or-nothing agree in distribution" begin
        # Every contact on a branching process is exposed exactly once, so the
        # marginal probability a vaccinated contact escapes infection is the
        # same for a leaky vaccine with `per_exposure_efficacy = e` and an all-or-nothing
        # one with `take = e`. Vaccinating everyone before the outbreak lets
        # the dose act on every exposure, so both must change containment by
        # the same amount.
        function containment(response, protection, seed)
            mv = MassVaccination(
                take = response, per_exposure_efficacy = protection, eligibility_time = 0.0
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
    mass(; kw...) = MassVaccination(; per_exposure_efficacy = 0.0, eligibility_time = 0.0, kw...)

    @testset "A dose that prevents symptoms leaves its cases asymptomatic" begin
        cases = run_cases(mass(symptom_efficacy = 1.0))
        @test !isempty(cases)
        @test all(is_asymptomatic, cases)
        @test all(i -> isnan(onset_time(i)), cases)
        @test !any(is_isolated, cases)
        @test all(i -> symptom_efficacy(i) == 1.0, cases)
    end

    @testset "A dose without the effect leaves symptoms alone" begin
        cases = run_cases(mass())
        @test !any(is_asymptomatic, cases)
        @test all(i -> isfinite(onset_time(i)), cases)
        @test any(is_isolated, cases)
    end

    @testset "A dose that takes effect after onset does not apply" begin
        cases = run_cases(mass(symptom_efficacy = 1.0, delay_to_immunity = 1000.0))
        @test !any(is_asymptomatic, cases)
        @test all(i -> isfinite(onset_time(i)), cases)
    end

    @testset "A ring dose given after the contact's record was built applies" begin
        ct = ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.0), Quarantine(duration = 7.0))
        model = ModelSpec(
            BranchingProcess(Poisson(2.0), Exponential(5.0));
            interventions = [ct, RingVaccination(per_exposure_efficacy = 0.0, symptom_efficacy = 1.0)],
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
        cases = run_cases(mass(symptom_efficacy = 0.5); n = 100)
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
                per_exposure_efficacy = 0.0, dose_delay = by_tracer, delay_to_immunity = by_tracer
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
            RingVaccination(; per_exposure_efficacy = 0.0, dose_delay = by_tracer),
        ],
    )
    p = individuals(simulate(model; rng = StableRNG(1)))[2].state
    @test p[:traced_by] == 3
    @test p[:vaccination_time] < p[:trace_time] + 30.0
end

@testset "A responder-only dose finishes where a case stays infectious for ever" begin
    # With no progression a case never recovers and its contacts keep coming.
    # A dose of `take = e, per_exposure_efficacy = 1` composes a block that is certain
    # and constant for a responder. It ends the contacts of the pair and the
    # run finishes.
    model = ModelSpec(
        HouseholdProcess(fill(6, 100), Exponential(0.5));
        attributes = clinical_presentation(incubation_period = Dirac(1.0)),
        interventions = [
            ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.0), Quarantine(duration = 7.0)),
            RingVaccination(take = 0.5, per_exposure_efficacy = 1.0),
        ]
    )
    state = simulate(model; rng = StableRNG(1))
    @test count(is_infected, individuals(state)) <= 600
    @test count(is_vaccinated, individuals(state)) > 0
end

@testset "A non-responder reads zero from `dose_value`" begin
    # A per-dose effect a vaccination type writes itself, outside the package.
    key(label) = EpiBranch._labelled_key(:custom_effect, label)
    v = RingVaccination(take = 0.5, per_exposure_efficacy = 1.0)
    reads = map(1:400) do i
        ind = Individual(id = i, parent_id = 0, infection_time = 10.0)
        EpiBranch._record_vaccination!(v, ind, 0.0, StableRNG(i))
        ind.state[key(:default)] = 0.7
        (
            vaccine_efficacy(ind),
            EpiBranch.dose_value(0.3, key, :default, ind),
            EpiBranch.dose_value(Beta(2, 2), key, :default, ind),
        )
    end
    @test all(r -> r[2] == (r[1] == 1.0 ? 0.3 : 0.0), reads)
    @test all(r -> r[3] == (r[1] == 1.0 ? 0.7 : 0.0), reads)
    # A person with no dose, or a full-response dose, reads the value itself.
    bare = Individual(id = 1, parent_id = 0, infection_time = 10.0)
    @test EpiBranch.dose_value(0.3, key, :default, bare) == 0.3
end

@testset "VaccineEffect refuses what it cannot take, with a message" begin
    err = try
        VaccineEffect(efficacy = 0.5)
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("per_exposure_efficacy", err.msg)
    @test_throws ArgumentError RingVaccination(efficacy = 0.5)
    @test_throws UndefKeywordError VaccineEffect()
    err = try
        VaccineEffect(per_exposure_efficacy = 0.5, take = Beta(2, 2))
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("take", err.msg)
    @test_throws ArgumentError VaccineEffect(per_exposure_efficacy = 0.5, take = (rng, ind) -> 0.5)
end
