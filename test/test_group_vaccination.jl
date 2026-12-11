# Build an Individual carrying the given group and state keys, initialised
# through the vaccination so `:vaccinated`/`:vaccination_time` start unset,
# matching what the engine does for a real contact.
function _group_member(gv, id, group; kwargs...)
    ind = Individual(id = id, state = Dict{Symbol, Any}(:group => group, kwargs...))
    EpiBranch.initialise_individual!(gv, ind, nothing)
    return ind
end

@testset "Group vaccination" begin
    @testset "Reaches every member of a triggered group and nobody outside it" begin
        gv = GroupVaccination(
            per_exposure_efficacy = 0.9, eligibility = OnLabConfirmation(),
            dose_delay = 2.0
        )
        state = empty_state(; rng = StableRNG(1))

        confirmed = _group_member(gv, 1, :A, test_positive = true)
        set_isolated!(confirmed, 5.0; release_time = Inf)
        other_a = _group_member(gv, 2, :A, test_positive = false)
        another_a = _group_member(gv, 3, :A, test_positive = false)
        b1 = _group_member(gv, 4, :B, test_positive = false)
        b2 = _group_member(gv, 5, :B, test_positive = false)
        new_contacts = [confirmed, other_a, another_a, b1, b2]
        append!(individuals(state), new_contacts)

        EpiBranch.apply_actions!(gv, state, new_contacts)

        @test is_vaccinated(confirmed)
        @test is_vaccinated(other_a)
        @test is_vaccinated(another_a)
        @test !is_vaccinated(b1)
        @test !is_vaccinated(b2)
    end

    @testset "Vaccination time is the trigger time plus the delay" begin
        gv = GroupVaccination(
            per_exposure_efficacy = 0.9, eligibility = OnLabConfirmation(),
            dose_delay = 3.0
        )
        state = empty_state(; rng = StableRNG(1))

        confirmed = _group_member(gv, 1, :A, test_positive = true)
        set_isolated!(confirmed, 6.0; release_time = Inf)
        member = _group_member(gv, 2, :A, test_positive = false)
        new_contacts = [confirmed, member]
        append!(individuals(state), new_contacts)

        EpiBranch.apply_actions!(gv, state, new_contacts)

        # The trigger occurs at the confirmed case's isolation time (the
        # default trigger time for a policy that does not override it), so
        # the dose lands 3 days after that.
        @test member.state[:vaccination_time] == 9.0
        @test confirmed.state[:vaccination_time] == 9.0
    end

    @testset "A distributional delay is drawn once per member" begin
        gv = GroupVaccination(
            per_exposure_efficacy = 0.9, eligibility = OnLabConfirmation(),
            dose_delay = Uniform(1.0, 4.0), delay_to_immunity = Uniform(5.0, 10.0)
        )
        state = empty_state(; rng = StableRNG(1))

        confirmed = _group_member(gv, 1, :A, test_positive = true)
        set_isolated!(confirmed, 6.0; release_time = Inf)
        members = [_group_member(gv, i, :A, test_positive = false) for i in 2:20]
        new_contacts = [confirmed; members]
        append!(individuals(state), new_contacts)

        EpiBranch.apply_actions!(gv, state, new_contacts)

        vacc_times = [m.state[:vaccination_time] for m in new_contacts]
        @test all(t -> 7.0 <= t <= 10.0, vacc_times)
        @test length(unique(vacc_times)) > 1
        for m in new_contacts
            delay = immunity_time(m) - m.state[:vaccination_time]
            @test 5.0 <= delay <= 10.0
        end
    end

    @testset "Records severity protection and immunity time on every member" begin
        gv = GroupVaccination(
            per_exposure_efficacy = 0.0, severity_efficacy = 0.4,
            delay_to_immunity = 5.0, dose_delay = 1.0
        )
        state = empty_state(; rng = StableRNG(1))

        confirmed = _group_member(gv, 1, :A, test_positive = true)
        set_isolated!(confirmed, 2.0; release_time = Inf)
        member = _group_member(gv, 2, :A, test_positive = false)
        new_contacts = [confirmed, member]
        append!(individuals(state), new_contacts)

        EpiBranch.apply_actions!(gv, state, new_contacts)

        for ind in new_contacts
            @test severity_efficacy(ind) == 0.4
            @test immunity_time(ind) == 8.0
        end
        @test GroupVaccination(per_exposure_efficacy = 0.9).severity_efficacy == 0.0
    end

    @testset "Waning decays protection against infection but not severity protection" begin
        decay(dt) = exp(-dt / 10.0)
        gv = GroupVaccination(
            per_exposure_efficacy = 0.9, severity_efficacy = 0.4,
            delay_to_immunity = 5.0, dose_delay = 1.0, waning = decay
        )
        state = empty_state(; rng = StableRNG(1))

        confirmed = _group_member(gv, 1, :A, test_positive = true)
        set_isolated!(confirmed, 2.0; release_time = Inf)
        member = _group_member(gv, 2, :A, test_positive = false)
        new_contacts = [confirmed, member]
        append!(individuals(state), new_contacts)

        EpiBranch.apply_actions!(gv, state, new_contacts)

        # Vaccinated at 2 + 1 = 3, immune from 3 + 5 = 8.
        risk = EpiBranch._susceptibility_risk(gv, member)
        @test risk.event_time == 8.0
        for exposure in (8.0, 18.0, 58.0)
            member.infection_time = exposure
            block = EpiBranch.sample_value(
                risk.block_probability, StableRNG(1), nothing, member, nothing
            )
            @test block ≈ 0.9 * decay(exposure - 8.0)
            @test severity_efficacy(member) == 0.4
        end
    end

    @testset "Members created after the trigger are still reached" begin
        gv = GroupVaccination(
            per_exposure_efficacy = 0.9, eligibility = OnLabConfirmation(),
            dose_delay = 1.0
        )
        state = empty_state(; rng = StableRNG(1))

        confirmed = _group_member(gv, 1, :A, test_positive = true)
        set_isolated!(confirmed, 4.0; release_time = Inf)
        first_gen = [confirmed]
        append!(individuals(state), first_gen)
        EpiBranch.apply_actions!(gv, state, first_gen)
        @test is_vaccinated(confirmed)

        # A member of the same group appearing only later
        # (the trigger already occurred) must still be vaccinated, at the same
        # group trigger time.
        latecomer = _group_member(gv, 2, :A, test_positive = false)
        second_gen = [latecomer]
        append!(individuals(state), second_gen)
        EpiBranch.apply_actions!(gv, state, second_gen)

        @test is_vaccinated(latecomer)
        @test latecomer.state[:vaccination_time] == confirmed.state[:vaccination_time]
    end

    @testset "An already-dosed member keeps its date on a later, earlier trigger" begin
        # `apply_actions!` has no settled/pending distinction of its own: it
        # never excludes an already-decided member from a later call's
        # candidates, so `intervention_actions` must keep that member's date
        # on its own.
        gv = GroupVaccination(
            per_exposure_efficacy = 0.9, eligibility = OnLabConfirmation(),
            dose_delay = 1.0
        )
        state = empty_state(; rng = StableRNG(1))

        confirmed = _group_member(gv, 1, :A, test_positive = true)
        set_isolated!(confirmed, 4.0; release_time = Inf)
        member = _group_member(gv, 2, :A, test_positive = false)
        first_gen = [confirmed, member]
        append!(individuals(state), first_gen)
        EpiBranch.apply_actions!(gv, state, first_gen)
        @test member.state[:vaccination_time] == 5.0

        # A later call's own case is confirmed earlier (isolated at 1),
        # moving the group's trigger earlier still.
        earlier_confirmed = _group_member(gv, 3, :A, test_positive = true)
        set_isolated!(earlier_confirmed, 1.0; release_time = Inf)
        second_gen = [earlier_confirmed]
        append!(individuals(state), second_gen)
        EpiBranch.apply_actions!(gv, state, second_gen)

        @test member.state[:vaccination_time] == 5.0
    end

    @testset "A pending member's dose moves earlier when the group's trigger moves earlier" begin
        # On a continuous-time race, cases settle in order of infection, not
        # in order of eligibility: a secondary case can be lab-confirmed
        # before the case that infected it. A dose already given from the
        # first trigger found must still move earlier for a member that has
        # not yet settled, once the group's true earliest trigger is known.
        gv = GroupVaccination(
            per_exposure_efficacy = 0.9, eligibility = OnLabConfirmation(),
            dose_delay = 1.0, delay_to_immunity = 3.0
        )
        state = empty_state(; rng = StableRNG(1))

        a = _group_member(gv, 1, :A, test_positive = false)
        b = _group_member(gv, 2, :A, test_positive = false)
        c = _group_member(gv, 3, :A, test_positive = false)
        append!(individuals(state), [a, b, c])
        members = [1, 2, 3]
        processed = falses(3)

        # `a` settles first, with a late trigger (isolated at 20).
        a.state[:test_positive] = true
        set_isolated!(a, 20.0; release_time = Inf)
        processed[1] = true
        state.max_infection_time = 5.0
        EpiBranch._apply_case_actions!(state, a, [gv], members, processed)
        @test b.state[:vaccination_time] == 21.0
        @test c.state[:vaccination_time] == 21.0

        # `b` settles next, with an earlier trigger (isolated at 8) than
        # `a`'s, despite settling later.
        b.state[:test_positive] = true
        set_isolated!(b, 8.0; release_time = Inf)
        processed[2] = true
        state.max_infection_time = 6.0
        EpiBranch._apply_case_actions!(state, b, [gv], members, processed)

        # `c` is still pending and had not yet been evaluated against the
        # stale dose, so it moves to the true, earlier trigger.
        @test c.state[:vaccination_time] == 9.0
        @test immunity_time(c) == 12.0
        # `b` had not settled its own dose against the old trigger either.
        @test b.state[:vaccination_time] == 9.0
        # `a` is already processed: its completed action keeps its date.
        @test a.state[:vaccination_time] == 21.0
    end

    @testset "An index case that never makes a contact is still vaccinated once settled" begin
        # The index case's chain dies out before it makes any contact, so it
        # is never offered as a candidate the old way (reading the contacts a
        # case made): only the settled-case offer this adds reaches it.
        clinical = clinical_presentation(
            incubation_period = LogNormal(1.5, 0.5), prob_asymptomatic = 0.0
        )
        iso = Isolation(delay = Exponential(0.5), duration = Inf)
        gv = GroupVaccination(
            per_exposure_efficacy = 0.9, eligibility = OnLabConfirmation(),
            dose_delay = 1.0
        )
        state = simulate(
            ModelSpec(
                BranchingProcess(Poisson(0.0), Exponential(5.0));
                interventions = [iso, gv], attributes = [clinical, groups(1)]
            );
            rng = StableRNG(1)
        )

        index = only(individuals(state))
        @test index.parent_id == 0
        @test is_vaccinated(index)
    end

    @testset "A case confirmed only after its own settlement still reaches its group" begin
        # The group's trigger (the confirmed case's own isolation) is set by
        # `resolve_individual!` while the case settles, after an offer to the
        # contacts it made already ran and found nothing to trigger on; the
        # per-case offer made once it has settled must still reach the group.
        gv = GroupVaccination(
            per_exposure_efficacy = 0.9, eligibility = OnLabConfirmation(),
            dose_delay = 1.0
        )
        state = empty_state(; rng = StableRNG(1))

        confirmed = _group_member(gv, 1, :A, test_positive = false)
        member = _group_member(gv, 2, :A, test_positive = false)
        append!(individuals(state), [confirmed, member])

        EpiBranch.apply_actions!(gv, state, [confirmed, member])
        @test !is_vaccinated(confirmed)
        @test !is_vaccinated(member)

        confirmed.state[:test_positive] = true
        set_isolated!(confirmed, 3.0; release_time = Inf)
        confirmed.infection_time = 3.0
        state.max_infection_time = 3.0
        processed = BitVector([true, false])
        EpiBranch._apply_case_actions!(state, confirmed, [gv], [1, 2], processed)

        @test is_vaccinated(confirmed)
        @test is_vaccinated(member)
        @test confirmed.state[:vaccination_time] == 4.0
        @test member.state[:vaccination_time] == 4.0
    end

    @testset "No triggering case leaves the group unvaccinated" begin
        gv = GroupVaccination(per_exposure_efficacy = 0.9, eligibility = OnLabConfirmation())
        state = empty_state(; rng = StableRNG(1))

        members = [_group_member(gv, i, :A, test_positive = false) for i in 1:3]
        append!(individuals(state), members)
        EpiBranch.apply_actions!(gv, state, members)

        @test !any(is_vaccinated, members)
    end

    @testset "Protection blocks only exposures after the trigger plus the delay" begin
        # `competing_risk` is inherited from `AbstractVaccination`'s
        # susceptibility risk, so the event time it reports is what actually
        # gates transmission: an exposure timed before it goes unblocked, one
        # timed after (or at) it is blocked with probability `per_exposure_efficacy`.
        gv = GroupVaccination(
            per_exposure_efficacy = 0.9, eligibility = OnLabConfirmation(),
            dose_delay = 2.0, delay_to_immunity = 5.0
        )
        state = empty_state(; rng = StableRNG(1))

        confirmed = _group_member(gv, 1, :A, test_positive = true)
        set_isolated!(confirmed, 10.0; release_time = Inf)
        member = _group_member(gv, 2, :A, test_positive = false)
        new_contacts = [confirmed, member]
        append!(individuals(state), new_contacts)
        EpiBranch.apply_actions!(gv, state, new_contacts)

        # Trigger at 10, dose at 12, immunity at 12 + 5 = 17.
        risk = EpiBranch.competing_risk(gv, confirmed, member, state)
        @test risk.event_time == 17.0
        @test risk.block_probability == member.state[:vaccine_efficacy]
    end

    @testset "Required fields include the group key and the eligibility's own fields" begin
        gv = GroupVaccination(per_exposure_efficacy = 0.9, eligibility = OnLabConfirmation())
        fields = EpiBranch.required_fields(gv)
        @test :group in fields
        @test :test_positive in fields

        custom = GroupVaccination(
            per_exposure_efficacy = 0.9, eligibility = OnSymptomOnset(),
            group_key = :community
        )
        fields2 = EpiBranch.required_fields(custom)
        @test :community in fields2
        @test :onset_time in fields2
    end

    @testset "Doses scale with group size, ring doses with ring size" begin
        clinical = clinical_presentation(
            incubation_period = LogNormal(1.5, 0.5), prob_asymptomatic = 0.0
        )
        iso = Isolation(delay = Exponential(0.5), duration = Inf)
        ct = ContactTracing(
            probability = 1.0, delay = Exponential(0.5),
            action = Quarantine(duration = Inf)
        )

        n_group_doses = 0
        n_ring_doses = 0
        for seed in 1:10
            attrs = [clinical, groups(3)]
            gv = GroupVaccination(per_exposure_efficacy = 0.9, eligibility = OnLabConfirmation())
            state_group = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(2.0), Exponential(5.0));
                    interventions = [iso, gv], attributes = attrs
                );
                max_cases = 60, rng = StableRNG(seed)
            )
            n_group_doses += count(is_vaccinated, individuals(state_group))

            rv = RingVaccination(per_exposure_efficacy = 0.9)
            state_ring = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(2.0), Exponential(5.0));
                    interventions = [iso, ct, rv], attributes = clinical
                );
                max_cases = 60, rng = StableRNG(seed)
            )
            n_ring_doses += count(is_vaccinated, individuals(state_ring))
        end

        # Every case triggers its whole (roughly population/3-sized) group,
        # whereas a ring dose only ever reaches directly traced contacts, so
        # the group strategy spends many more doses on the same outbreaks.
        @test n_group_doses > n_ring_doses
    end

    @testset "Fallback composition: ring vaccination first leaves group vaccination to fill the rest" begin
        clinical = clinical_presentation(
            incubation_period = LogNormal(1.5, 0.5), prob_asymptomatic = 0.0
        )
        iso = Isolation(delay = Exponential(0.5), duration = Inf)
        ct = ContactTracing(
            probability = 0.3, delay = Exponential(0.5),
            action = Quarantine(duration = Inf)
        )
        rv = RingVaccination(per_exposure_efficacy = 0.9)
        gv = GroupVaccination(per_exposure_efficacy = 0.9, eligibility = OnLabConfirmation())
        attrs = [clinical, groups(2)]

        n_vaccinated = 0
        for seed in 1:10
            state = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(2.0), Exponential(5.0));
                    interventions = [iso, ct, rv, gv], attributes = attrs
                );
                max_cases = 60, rng = StableRNG(seed)
            )

            # A dose recorded by the ring is not overwritten by the group pass:
            # every vaccinated individual has a single, well-defined vaccination
            # time, whichever of the two interventions set it.
            for ind in individuals(state)
                if is_vaccinated(ind)
                    @test isfinite(ind.state[:vaccination_time])
                end
            end
            n_vaccinated += count(is_vaccinated, individuals(state))
        end
        @test n_vaccinated > 0
    end

    @testset "Coverage is drawn once per member, however often the group returns" begin
        gv = GroupVaccination(
            per_exposure_efficacy = 0.9, eligibility = OnLabConfirmation(),
            coverage = 0.5
        )
        state = empty_state(; rng = StableRNG(2))

        confirmed = _group_member(gv, 1, :A, test_positive = true)
        set_isolated!(confirmed, 5.0; release_time = Inf)
        members = [_group_member(gv, i, :A, test_positive = false) for i in 2:201]
        append!(individuals(state), [confirmed; members])

        EpiBranch.apply_actions!(gv, state, [confirmed])
        first_round = Set(ind.id for ind in members if is_vaccinated(ind))
        # Half of 200 members, up to the sampling noise of a fair coin.
        @test 70 < length(first_round) < 130

        # The group comes back in each later round, once for every member that
        # turns up among the new contacts. Nobody who declined is asked again.
        for _ in 1:10
            EpiBranch.apply_actions!(gv, state, [members[1]])
        end
        @test Set(ind.id for ind in members if is_vaccinated(ind)) == first_round
    end
end

@testset "Repeat visits composed from coverage and dose delay" begin
    visit_times = [0.0, 7.0, 14.0]
    reach = 0.6
    first_reached = [reach * (1 - reach)^(i - 1) for i in eachindex(visit_times)]
    campaign_reach = sum(first_reached)
    delay = DiscreteNonParametric(visit_times, first_reached ./ campaign_reach)
    willingness = (rng, ind) -> (ind.state[:willing] = rand(rng) < 0.9)
    gv = GroupVaccination(
        per_exposure_efficacy = 0.8, delay_to_immunity = 2.0,
        coverage = (rng, ind) -> ind.state[:willing] ? campaign_reach : 0.0,
        dose_delay = delay
    )

    function campaign(seed)
        campaign_state = EpiBranch.new_state(
            BranchingProcess(Poisson(1.0), Exponential(5.0)),
            EpiBranch.AbstractClinicalTransition[], willingness, StableRNG(seed)
        )
        EpiBranch.add_individuals!(
            campaign_state, 4000, [gv];
            setup = (ind, i) -> (ind.state[:group] = :A)
        )
        individuals(campaign_state)[1].infection_time = 0.0
        individuals(campaign_state)[1].state[:infected] = true
        individuals(campaign_state)[1].state[:test_positive] = true
        set_isolated!(individuals(campaign_state)[1], 5.0; release_time = Inf)
        EpiBranch.apply_actions!(gv, campaign_state, individuals(campaign_state))
        return campaign_state
    end

    state = campaign(19)
    for (i, time) in enumerate(visit_times)
        share = count(
            ind -> is_vaccinated(ind) &&
                ind.state[:vaccination_time] == 5.0 + time,
            individuals(state)
        ) / length(individuals(state))
        @test isapprox(share, 0.9 * first_reached[i]; atol = 0.025)
    end
    refused = filter(ind -> !ind.state[:willing], individuals(state))
    absent = filter(ind -> ind.state[:willing] && !is_vaccinated(ind), individuals(state))
    later = filter(
        ind -> is_vaccinated(ind) && ind.state[:vaccination_time] > 5.0,
        individuals(state)
    )
    @test !isempty(refused)
    @test !isempty(absent)
    @test !isempty(later)
    @test all(ind -> !is_vaccinated(ind), refused)
    @test all(ind -> immunity_time(ind) == ind.state[:vaccination_time] + 2.0, later)

    outcomes(st) = [
        (
            ind.state[:willing], is_vaccinated(ind),
            ind.state[:vaccination_time],
        ) for ind in individuals(st)
    ]
    original = outcomes(state)
    @test isequal(outcomes(campaign(19)), original)
    for _ in 1:5
        EpiBranch.apply_actions!(gv, state, individuals(state))
    end
    @test isequal(outcomes(state), original)

    # Another labelled dose can have different willingness without altering this one.
    boost = GroupVaccination(per_exposure_efficacy = 0.8, dose_label = :boost, dose_delay = Dirac(21.0))
    for ind in individuals(state)
        EpiBranch.initialise_individual!(boost, ind, state)
    end
    EpiBranch.apply_actions!(boost, state, individuals(state))
    @test all(ind -> is_vaccinated(ind; dose_label = :boost), refused)
    @test isequal(outcomes(state), original)
end

@testset "The group-to-members index tracks new individuals without rescanning old ones" begin
    state = empty_state(BranchingProcess(Poisson(0.0)); rng = StableRNG(1))
    append!(
        individuals(state),
        [Individual(id = i, state = Dict{Symbol, Any}(:group => (i <= 2 ? :A : :B))) for i in 1:3]
    )
    @test Set(EpiBranch._group_members(state, :group, :A)) == Set([1, 2])
    @test Set(EpiBranch._group_members(state, :group, :B)) == Set([3])
    @test EpiBranch._group_members(state, :group, :C) == Int[]

    # A member of an already-queried group, created after that query, is
    # still found: the cache only skips ids it has already seen, not groups.
    push!(individuals(state), Individual(id = 4, state = Dict{Symbol, Any}(:group => :A)))
    @test Set(EpiBranch._group_members(state, :group, :A)) == Set([1, 2, 4])

    # A different `group_key` gets its own cache.
    individuals(state)[1].state[:household] = :H1
    individuals(state)[2].state[:household] = :H1
    @test Set(EpiBranch._group_members(state, :household, :H1)) == Set([1, 2])
    @test Set(EpiBranch._group_members(state, :group, :A)) == Set([1, 2, 4])

    # The index lives in the run's `scratch`, which an intervention keys
    # however it likes, so nothing on the state is specific to this one.
    @test haskey(state.scratch, (:group_members, :group))
    @test haskey(state.scratch, (:group_members, :household))
    state.scratch[:anything_else] = 42
    @test Set(EpiBranch._group_members(state, :group, :A)) == Set([1, 2, 4])
end

@testset "Group vaccination reaches members a branching process creates later" begin
    # One group: once the first case shows symptoms, every member is dosed,
    # including the contacts the outbreak has not yet created.
    model = BranchingProcess(Poisson(2.0), Gamma(2.5, 2.0))
    clinical = clinical_presentation(incubation_period = LogNormal(1.4, 0.4))
    attributes = (rng, ind) -> (clinical(rng, ind); groups(1)(rng, ind))
    gv = GroupVaccination(per_exposure_efficacy = 1.0, eligibility = OnSymptomOnset(), dose_delay = 0.0)
    spec(ivs) = ModelSpec(model; interventions = ivs, attributes)
    @test contained(spec([gv])) > contained(spec(AbstractIntervention[])) + 0.5
end

@testset "Group vaccination is triggered only by infected members" begin
    # Low susceptibility blocks most exposed contacts, which still hold a
    # provisional onset. No dose may precede the earliest infected onset.
    attributes = [
        groups(1), clinical_presentation(incubation_period = Gamma(2.0, 2.0)),
        transmission_traits(susceptibility = 0.3),
    ]
    gv = GroupVaccination(per_exposure_efficacy = 0.5, eligibility = OnSymptomOnset(), dose_delay = 0.0)
    model = BranchingProcess(Poisson(4.0), Gamma(2.0, 2.0))
    early = 0
    dosed = 0
    for s in 1:40
        st = simulate(
            ModelSpec(model; attributes, interventions = [gv]);
            max_cases = 50, rng = StableRNG(s)
        )
        onsets = [
            onset_time(i) for i in st.individuals
                if is_infected(i) && !isnan(onset_time(i))
        ]
        first_dose = minimum(get(i.state, :vaccination_time, Inf) for i in st.individuals)
        (isempty(onsets) || !isfinite(first_dose)) && continue
        dosed += 1
        early += first_dose < minimum(onsets) - 1.0e-9
    end
    @test dosed > 0
    @test early == 0
end

# Counts how often the trigger of the group is worked out from a member.
struct _CountedEligibility <: EpiBranch.TraceEligibility
    calls::Base.RefValue{Int}
end
function EpiBranch.is_eligible(e::_CountedEligibility, infector, contact, state)
    e.calls[] += 1
    return true
end
EpiBranch.trigger_time(::_CountedEligibility, infector, state) = infector.infection_time

@testset "Group vaccination costs time in the new members, not the group size" begin
    n = 400
    counter = _CountedEligibility(Ref(0))
    gv = GroupVaccination(per_exposure_efficacy = 0.9, eligibility = counter, dose_delay = 0.0)
    state = empty_state(; rng = StableRNG(1))
    members = [_group_member(gv, i, :A) for i in 1:n]
    for (i, m) in enumerate(members)
        m.infection_time = Float64(i)
    end
    # Each case in turn joins the group and is offered its dose, as in a race
    # that settles one case after another.
    for m in members
        push!(individuals(state), m)
        EpiBranch.apply_actions!(gv, state, [m])
    end
    # Reading every member on every call would take about n^2 / 2 checks.
    @test counter.calls[] <= 3n
    # The trigger is that of the first case, and every member is dosed on it.
    @test all(is_vaccinated, members)
    @test all(m -> m.state[:vaccination_time] == 1.0, members)
end

@testset "A copied person keeps the action cache entries of an intervention holding a vector" begin
    gv = GroupVaccination(
        per_exposure_efficacy = 0.9, eligibility = OnLabConfirmation(),
        dose_delay = DiscreteNonParametric([1.0, 2.0, 3.0], [0.2, 0.3, 0.5])
    )
    ind = _group_member(gv, 1, :A)
    draw = EpiBranch.action_draw!(() -> 2.0, ind, EpiBranch._action_key(gv, :delay))
    EpiBranch.action_cache(ind)[EpiBranch._trigger_cache_key(gv)] = 4.0

    for copied in (deepcopy(ind), deepcopy([ind])[1])
        cache = EpiBranch.action_cache(copied)
        @test get(cache, EpiBranch._trigger_cache_key(gv), nothing) == 4.0
        @test EpiBranch.action_draw!(() -> 9.0, copied, EpiBranch._action_key(gv, :delay)) == draw
    end
end
