struct AppointmentAction <: EpiBranch.AbstractIntervention end
EpiBranch.capacity_key(::AppointmentAction) = :attended
EpiBranch.capacity_time_key(::AppointmentAction) = :appointment_time
EpiBranch.discovers_actions(::AppointmentAction) = true
function EpiBranch.intervention_actions(iv::AppointmentAction, state, candidates)
    return [
        EpiBranch.InterventionAction(
            ind, ind.state[:appointment_time],
            (person, time, st) -> (person.state[:attended] = true)
        )
            for ind in candidates if !get(ind.state, :attended, false)
    ]
end

# Proposes one action dated well into the future; its effect reads the
# clock it actually runs on (`state.max_infection_time`) rather than the one
# in force when it was admitted, and returns a further action of its own.
struct DeferredCheckIn <: EpiBranch.AbstractIntervention end
EpiBranch.discovers_actions(::DeferredCheckIn) = true
function EpiBranch.intervention_actions(::DeferredCheckIn, state, candidates)
    return [
        EpiBranch.InterventionAction(
            ind, 10.0,
            (person, at, st) -> begin
                person.state[:seen_max_infection_time] = st.max_infection_time
                return [
                    EpiBranch.InterventionAction(
                        person, at + 1.0,
                        (follow, at2, st2) -> (follow.state[:followed_up] = true)
                    ),
                ]
            end
        )
            for ind in candidates if !haskey(ind.state, :seen_max_infection_time)
    ]
end

# An intervention with an `action_candidates` method of its own, narrowing its
# candidates to a single, fixed person rather than taking the default's
# "current plus the contacts it can reach".
struct SoleTargetAction <: EpiBranch.AbstractIntervention
    target::Int
end
function EpiBranch.action_candidates(
        iv::SoleTargetAction, state, current, traced, is_pending, members, contacts
    )
    return [individuals(state)[iv.target]]
end

# A `start_after` trigger written outside the package, gating each
# `InterventionAction` by a group count carried on the action's own
# individual rather than by the population as a whole.
struct _DistrictTrigger <: EpiBranch.AbstractTrigger
    threshold::Int
end
EpiBranch.is_triggered!(::_DistrictTrigger, state) = true
function EpiBranch.is_triggered!(t::_DistrictTrigger, state, action)
    return get(action.individual.state, :district_cases, 0) >= t.threshold
end

@testset "Intervention action admission" begin
    newstate() = empty_state(BranchingProcess(Poisson(0.0)); rng = StableRNG(18))
    for wrap in (
            v -> Scheduled(
                CapacityConstrained(
                    v; budget_per_period = 1.0, period = 1.0,
                    unused_budget = ExpireUnused()
                );
                start_time = 10.0, end_time = 12.0
            ),
            v -> CapacityConstrained(
                Scheduled(v; start_time = 10.0, end_time = 12.0);
                budget_per_period = 1.0, period = 1.0, unused_budget = ExpireUnused()
            ),
        )
        state = newstate()
        contacts = [
            Individual(id = i, state = Dict{Symbol, Any}(:appointment_time => t))
                for (i, t) in enumerate([9.0, 11.0, 13.0])
        ]
        append!(individuals(state), contacts)
        iv = wrap(AppointmentAction())
        EpiBranch.apply_actions!(iv, state, contacts)
        @test [get(i.state, :attended, false) for i in contacts] == [false, true, false]
        @test state.max_infection_time == 0.0

        # The admitted appointment used the budget of day 11, its own date,
        # though the call that admitted it ran on day 0.
        cc = iv isa CapacityConstrained ? iv : iv.intervention
        state.max_infection_time = 11.0
        @test capacity_usage(cc, state).used == 1
        state.max_infection_time = 0.0
        @test capacity_usage(cc, state).used == 0
    end

    state = newstate()
    calls = Ref(0)
    rv = RingVaccination(
        leaky_efficacy = (rng, ind) -> (calls[] += 1; 0.8),
        dose_delay = (rng, ind) -> (calls[] += 1; 2.0)
    )
    ind = Individual(
        id = 1, state = Dict{Symbol, Any}(
            :traced => true, :trace_time =>
                10.0
        )
    )
    EpiBranch.initialise_individual!(rv, ind, state)
    push!(individuals(state), ind)
    blocked = CapacityConstrained(rv; budget_per_period = 0.0)
    EpiBranch.apply_actions!(blocked, state, [ind])
    @test calls[] == 1
    @test !is_vaccinated(ind)
    # Earlier discovery draws the delay afresh for the new trace; the dose is
    # then admitted on the date that draw gives.
    ind.state[:trace_time] = 8.0
    @test only(EpiBranch.intervention_actions(rv, state, [ind])).time == 10.0
    EpiBranch.apply_actions!(rv, state, [ind])
    @test calls[] == 3
    @test ind.state[:vaccination_time] == 10.0
    # A trace found earlier than the admitted dose's own trigger moves it,
    # drawing the delay afresh for that trace.
    ind.state[:trace_time] = 5.0
    EpiBranch.apply_actions!(rv, state, [ind])
    @test calls[] == 4
    @test ind.state[:vaccination_time] == 7.0
    @test !("_intervention_actions" in names(linelist(state)))

    declined = RingVaccination(leaky_efficacy = 0.8, coverage = (rng, ind) -> (calls[] += 1; 0.0))
    other = Individual(
        id = 2, state = Dict{Symbol, Any}(
            :traced => true, :trace_time =>
                1.0
        )
    )
    EpiBranch.initialise_individual!(declined, other, state)
    push!(individuals(state), other)
    EpiBranch.apply_actions!(declined, state, [other])
    EpiBranch.apply_actions!(declined, state, [other])
    @test calls[] == 5
    @test !is_vaccinated(other)
    @test_throws ArgumentError EpiBranch.apply_actions!(
        Isolation(delay = Exponential(1.0), duration = Inf), state, [other]
    )
end

@testset "a start_after trigger can read the action it gates" begin
    state = empty_state(BranchingProcess(Poisson(0.0)); rng = StableRNG(18))
    low, high = (
        Individual(
            id = i, state = Dict{Symbol, Any}(
                :appointment_time => 1.0, :district_cases => cases
            )
        )
            for (i, cases) in enumerate((2, 9))
    )
    append!(individuals(state), [low, high])
    scheduled = Scheduled(AppointmentAction(); start_after = _DistrictTrigger(5))

    EpiBranch.apply_actions!(scheduled, state, [low, high])
    @test !get(low.state, :attended, false)
    @test get(high.state, :attended, false)

    # The two-argument form still answers call sites with no action to offer,
    # such as `resolve_individual!`'s own gate.
    @test EpiBranch.is_active(scheduled, state)
end

@testset "A pending contact's ring dose moves earlier when a later infector traces it sooner" begin
    # On a continuous-time race, infectors settle in order of infection, not
    # of isolation: one that is infected later can still isolate, and so
    # trace a shared contact earlier than one infected before it. A dose
    # already given from the first trace found must move to a genuinely
    # earlier one found afterwards, for a contact still pending its own
    # infection.
    state = empty_state(BranchingProcess(Poisson(0.0)); rng = StableRNG(1))
    rv = RingVaccination(leaky_efficacy = 0.9, dose_delay = 1.0, delay_to_immunity = 3.0)
    a = Individual(id = 1, state = Dict{Symbol, Any}())
    b = Individual(id = 2, state = Dict{Symbol, Any}())
    ind = Individual(id = 3, state = Dict{Symbol, Any}(:traced => true))
    EpiBranch.initialise_individual!(rv, ind, state)
    append!(individuals(state), [a, b, ind])
    members = [1, 2, 3]
    processed = falses(3)
    # The walk's reach is passed as `traced`, so `contacts` only stands in for
    # a model that names contacts, which ring vaccination needs to be offered.
    contacts(id, state) = Int[]

    # `a` settles first, tracing `ind` late.
    ind.state[:trace_time] = 20.0
    processed[1] = true
    EpiBranch._apply_case_actions!(state, a, [rv], members, processed, contacts, nothing, [ind.id])
    @test ind.state[:vaccination_time] == 21.0

    # `b` settles next, despite having isolated, and so traced `ind`, earlier.
    ind.state[:trace_time] = 5.0
    processed[2] = true
    EpiBranch._apply_case_actions!(state, b, [rv], members, processed, contacts, nothing, [ind.id])
    @test ind.state[:vaccination_time] == 6.0
    @test immunity_time(ind) == 9.0
end

@testset "An earlier re-trace does not move a dose before the dose it requires" begin
    state = empty_state(BranchingProcess(Poisson(0.0)); rng = StableRNG(1))
    rv = RingVaccination(
        leaky_efficacy = 0.9, dose_delay = 1.0, requires_dose = :prime, dose_label = :boost
    )
    a = Individual(id = 1, state = Dict{Symbol, Any}())
    b = Individual(id = 2, state = Dict{Symbol, Any}())
    ind = Individual(id = 3, state = Dict{Symbol, Any}(:traced => true))
    ind.state[EpiBranch._vaccinated_key(:prime)] = true
    ind.state[EpiBranch._vaccination_time_key(:prime)] = 10.0
    EpiBranch.initialise_individual!(rv, ind, state)
    append!(individuals(state), [a, b, ind])
    members = [1, 2, 3]
    processed = falses(3)
    contacts(id, state) = Int[]
    boost_time = EpiBranch._vaccination_time_key(:boost)

    ind.state[:trace_time] = 20.0
    processed[1] = true
    EpiBranch._apply_case_actions!(state, a, [rv], members, processed, contacts, nothing, [ind.id])
    @test ind.state[boost_time] == 21.0

    # A trace at 5 would date the booster at 6, before the prime at 10.
    ind.state[:trace_time] = 5.0
    processed[2] = true
    EpiBranch._apply_case_actions!(state, b, [rv], members, processed, contacts, nothing, [ind.id])
    @test ind.state[boost_time] == 21.0
end

@testset "A withdrawn ring dose is not read as already given" begin
    # `_withdraw_dose!` clears the dose once settlement shows it was given
    # outside the window, but a later, earlier-trigger call must still take
    # the genuine first-dose path below. Its stale cached trigger would
    # otherwise route it into the "already has a dose" branch instead.
    state = empty_state(BranchingProcess(Poisson(0.0)); rng = StableRNG(1))
    rv = RingVaccination(leaky_efficacy = 0.9, dose_delay = 1.0, eligibility_window = 2.0)
    ind = Individual(id = 1, state = Dict{Symbol, Any}(:traced => true))
    EpiBranch.initialise_individual!(rv, ind, state)
    ind.infection_time = NaN
    push!(individuals(state), ind)

    ind.state[:trace_time] = 20.0
    first_dose = only(EpiBranch.intervention_actions(rv, state, [ind]))
    first_dose.claim!(ind, first_dose.time, state)
    @test ind.state[:vaccination_time] == 21.0

    # Settling an exposure far outside the window withdraws the dose.
    ind.infection_time = 0.0
    EpiBranch.on_infection_settled!(rv, ind, state, StableRNG(1))
    @test !ind.state[:vaccinated]

    # An earlier re-trace would revise a genuine dose, but a dose given at
    # 6.0 against an exposure at 0.0 is still outside the window. This call
    # must reject it exactly as a first offer would, not re-vaccinate.
    ind.state[:trace_time] = 5.0
    @test isempty(EpiBranch.intervention_actions(rv, state, [ind]))
end

@testset "Ring vaccination times a dose only from a recorded isolation" begin
    # A traced contact with no `:trace_time` falls back to its isolation, which
    # counts only when the isolation was recorded as a detection.
    state = empty_state(BranchingProcess(Poisson(0.0)); rng = StableRNG(18))
    rv = RingVaccination(leaky_efficacy = 0.8, dose_delay = 2.0)
    function traced_contact(id, unrecorded)
        ind = Individual(id = id, state = Dict{Symbol, Any}(:traced => true))
        EpiBranch.initialise_individual!(rv, ind, state)
        set_isolated!(ind, 5.0; release_time = Inf, unrecorded)
        push!(individuals(state), ind)
        return ind
    end

    unrecorded = traced_contact(1, true)
    @test isempty(EpiBranch.intervention_actions(rv, state, [unrecorded]))

    recorded = traced_contact(2, false)
    @test only(EpiBranch.intervention_actions(rv, state, [recorded])).time == 7.0
end

# Offered `current` and every member not yet settled, so the boundaries below
# are drawn by settlement and timing alone.
function EpiBranch.action_candidates(
        ::AppointmentAction, state, current, traced, is_pending, members, contacts
    )
    return [individuals(state)[id] for id in members if id == current.id || is_pending(id)]
end
@testset "Per-case action boundaries" begin
    state = empty_state(BranchingProcess(Poisson(0.0)); rng = StableRNG(18))
    append!(
        individuals(state),
        [
            Individual(id = i, state = Dict{Symbol, Any}(:appointment_time => t))
                for (i, t) in enumerate([12.0, 12.0, 12.0, 10.0])
        ]
    )
    state.max_infection_time = 11.0
    # `AppointmentAction` needs no named contacts (its candidates are
    # `current` and everyone not yet processed), so a `contacts` function is
    # passed only to stand in for a model that supplies one;
    # `needs_contacts`'s conservative default would otherwise skip it on a
    # call with none, as a model without named contacts does on the race.
    contacts(id, state) = Int[]
    EpiBranch._apply_case_actions!(
        state, individuals(state)[1],
        [AppointmentAction()], [1, 2, 3, 4], [true, false, true, false], contacts
    )
    @test [get(i.state, :attended, false) for i in individuals(state)] ==
        [true, true, false, false]
    @test EpiBranch._apply_case_actions!(
        state, individuals(state)[1], [],
        [1, 2, 3, 4], [true, false, true, false], contacts
    ) === nothing
    @test EpiBranch.acts_on_population(MassVaccination(leaky_efficacy = 0.8, eligibility_time = 1.0))
    @test !EpiBranch.acts_on_population(GroupVaccination(leaky_efficacy = 0.8))
    @test !EpiBranch.acts_on_population(RingVaccination(leaky_efficacy = 0.8))
    @test EpiBranch.acts_on_population(
        Scheduled(MassVaccination(leaky_efficacy = 0.8, eligibility_time = 1.0); start_time = 1.0)
    )
    @test !EpiBranch.needs_contacts(GroupVaccination(leaky_efficacy = 0.8))
    @test EpiBranch.needs_contacts(RingVaccination(leaky_efficacy = 0.8))
    @test EpiBranch.needs_contacts(AppointmentAction())
    @test !EpiBranch.needs_contacts(
        Scheduled(GroupVaccination(leaky_efficacy = 0.8); start_time = 1.0)
    )
    broken = Scheduled(AppointmentAction(), state -> error("predicate failed"))
    @test_throws ErrorException EpiBranch.apply_actions!(broken, state, [individuals(state)[3]])
    @test state.max_infection_time == 11.0
end

@testset "A dose's revise-earlier policy is a dispatched trait, not a branch in the body" begin
    @test !EpiBranch.may_revise(AppointmentAction(), 20.0, 5.0)
    rv = RingVaccination(leaky_efficacy = 0.8)
    @test EpiBranch.may_revise(rv, 20.0, 5.0)
    @test !EpiBranch.may_revise(rv, 5.0, 20.0)
    @test !EpiBranch.may_revise(rv, 5.0, 5.0)
    gv = GroupVaccination(leaky_efficacy = 0.8)
    @test EpiBranch.may_revise(gv, 20.0, 5.0)
    @test !EpiBranch.may_revise(gv, 5.0, 20.0)
    @test !EpiBranch.may_revise(gv, 5.0, 5.0)
    @test EpiBranch.may_revise(Scheduled(gv; start_time = 1.0), 20.0, 5.0)
end

@testset "InterventionAction accepts claim! as a keyword, as documented" begin
    action = EpiBranch.InterventionAction(
        nothing, 1.0, (ind, time, state) -> nothing;
        claim! = (ind, time, state) -> :claimed
    )
    @test action.claim!(nothing, 1.0, nothing) == :claimed
end

@testset "is_settled reflects a continuous-time race's own round of discovery" begin
    state = empty_state(BranchingProcess(Poisson(0.0)); rng = StableRNG(1))
    append!(
        individuals(state),
        [Individual(id = i, state = Dict{Symbol, Any}(:appointment_time => 1.0)) for i in 1:2]
    )
    current, other = individuals(state)
    @test !EpiBranch.is_settled(state, current)
    @test !EpiBranch.is_settled(state, other)
    EpiBranch._apply_case_actions!(
        state, current, [AppointmentAction()], [1, 2], [true, false]
    )
    # `current`'s own round is done, so it is now settled; `other`, never the
    # current case of a round, is still pending.
    @test EpiBranch.is_settled(state, current)
    @test !EpiBranch.is_settled(state, other)
end

struct _UndeclaredAction <: AbstractIntervention end
EpiBranch.intervention_actions(::_UndeclaredAction, state, candidates) = nothing
EpiBranch.discovers_actions(::_UndeclaredAction) = true

@testset "Continuous-time candidates scale with the ring or group, not the population" begin
    # A settled case's own ring or group is tiny; most of the population is
    # neither traced by it nor in its group, and must never be materialised
    # as a candidate just because it is still pending.
    n = 500
    members = collect(1:n)
    processed = falses(n)
    pos = Dict(id => k for (k, id) in enumerate(members))
    is_pending = id -> EpiBranch._pending(id, members, processed, pos)
    state = empty_state(BranchingProcess(Poisson(0.0)); rng = StableRNG(1))
    append!(individuals(state), [Individual(id = i) for i in 1:n])
    current = individuals(state)[1]

    rv = RingVaccination(leaky_efficacy = 0.8)
    contacts = (id, st) -> id == 1 ? (2, 3) : ()
    ring_candidates = EpiBranch.action_candidates(
        rv, state, current, nothing, is_pending, members, contacts
    )
    @test length(ring_candidates) == 3
    @test Set(ind.id for ind in ring_candidates) == Set([1, 2, 3])

    # A wrapper such as `CapacityConstrained` forwards to the intervention it
    # wraps, instead of falling back to the default.
    wrapped_candidates = EpiBranch.action_candidates(
        CapacityConstrained(rv; budget_per_period = Inf),
        state, current, nothing, is_pending, members, contacts
    )
    @test Set(ind.id for ind in wrapped_candidates) == Set(ind.id for ind in ring_candidates)

    gv = GroupVaccination(leaky_efficacy = 0.8)
    for i in 1:3
        individuals(state)[i].state[:group] = :A
    end
    # The trigger for the group comes from a confirmed member, `current`.
    individuals(state)[1].state[:test_positive] = true
    set_isolated!(individuals(state)[1], 5.0; release_time = Inf)
    for i in 4:n
        individuals(state)[i].state[:group] = i
    end
    group_candidates = EpiBranch.action_candidates(
        gv, state, current, nothing, is_pending, members, contacts
    )
    @test length(group_candidates) == 3
    @test Set(ind.id for ind in group_candidates) == Set([1, 2, 3])

    # Any other intervention proposing actions is offered, by default, the
    # case and the contacts it names, the ring's own set.
    undeclared_candidates = EpiBranch.action_candidates(
        _UndeclaredAction(), state, current, nothing, is_pending, members, contacts
    )
    @test Set(ind.id for ind in undeclared_candidates) == Set([1, 2, 3])
end

@testset "A custom intervention can narrow its own action candidates" begin
    n = 500
    members = collect(1:n)
    processed = falses(n)
    pos = Dict(id => k for (k, id) in enumerate(members))
    is_pending = id -> EpiBranch._pending(id, members, processed, pos)
    state = empty_state(BranchingProcess(Poisson(0.0)); rng = StableRNG(1))
    append!(individuals(state), [Individual(id = i) for i in 1:n])

    # `current` here is not the target: a custom method answers however it
    # likes, not just the default's "current plus its contacts".
    current = individuals(state)[2]
    candidates = EpiBranch.action_candidates(
        SoleTargetAction(1), state, current, nothing, is_pending, members, nothing
    )
    @test length(candidates) == 1
    @test only(candidates).id == 1
end

@testset "Existing-dose effects require admission" begin
    rv = RingVaccination(leaky_efficacy = 0.0, post_exposure_efficacy = 1.0)
    for active in (false, true),
            wrap in (
                v -> Scheduled(v, st -> active),
                v -> Scheduled(CapacityConstrained(v; budget_per_period = 0.0), st -> active),
                v -> CapacityConstrained(Scheduled(v, st -> active); budget_per_period = 0.0),
            )

        state = empty_state(BranchingProcess(Poisson(0.0)); rng = StableRNG(18))
        ind = Individual(
            id = 1, infection_time = 1.0,
            state = Dict{Symbol, Any}(
                :traced => true, :trace_time => 1.0,
                :incubation_period => 10.0, :vaccinated => true, :vaccination_time => 2.0
            )
        )
        push!(individuals(state), ind)
        state.max_infection_time = 3.0
        iv = wrap(rv)
        actions = EpiBranch.intervention_actions(iv, state, [ind])
        @test !haskey(ind.state, :infection_aborted_time)
        @test only(actions).time == 3.0
        EpiBranch.apply_actions!(iv, state, [ind])
        @test get(ind.state, :infection_aborted_time, Inf) == (active ? 2.0 : Inf)
        @test ind.state[:vaccination_time] == 2.0
        @test !haskey(ind.state, :capacity_admission_time_vaccinated)
    end
end

struct RecordedProtection <: EpiBranch.AbstractIntervention end
EpiBranch.persistent_competing_risks(::RecordedProtection) = true
function EpiBranch.competing_risk(::RecordedProtection, parent, contact, state)
    haskey(contact.state, :protected_at) || return nothing
    return Risk(event_time = contact.state[:protected_at], block_probability = 1.0)
end

@testset "Recorded effects persist beyond delivery admission" begin
    process = BranchingProcess(Dirac(9), Dirac(20.0))
    vaccine = MassVaccination(leaky_efficacy = 1.0, eligibility_time = 10.0)
    wraps = (
        v -> Scheduled(v; start_time = 10.0, end_time = 10.0),
        v -> Scheduled(
            CapacityConstrained(v; budget_per_period = Inf);
            start_time = 10.0, end_time = 10.0
        ),
        v -> CapacityConstrained(
            Scheduled(v; start_time = 10.0, end_time = 10.0);
            budget_per_period = Inf
        ),
    )
    for wrap in wraps
        iv = wrap(vaccine)
        state = simulate(
            ModelSpec(process; interventions = [iv]);
            max_generations = 1, rng = MersenneTwister(1)
        )
        @test count(is_vaccinated, individuals(state)) == 10
        @test state.cumulative_cases == 1
        contact = individuals(state)[2]
        state.max_infection_time = 30.0
        risk = EpiBranch.competing_risk(iv, individuals(state)[1], contact, state)
        @test risk.event_time == 10.0
        @test risk.block_probability == 1.0
    end
    state = EpiBranch.new_state(
        process,
        EpiBranch.AbstractClinicalTransition[], NoAttributes(), StableRNG(18)
    )
    parent = Individual(id = 1)
    contact = Individual(id = 2)
    iv = Scheduled(RecordedProtection(), st -> false)
    @test EpiBranch.competing_risk(iv, parent, contact, state) === nothing
    contact.state[:protected_at] = 10.0
    @test EpiBranch.competing_risk(iv, parent, contact, state).event_time == 10.0
    @test !EpiBranch.persistent_competing_risks(AppointmentAction())
    @test EpiBranch.competing_risk(
        Scheduled(AppointmentAction(), st -> false),
        parent, contact, state
    ) === nothing
end

@testset "A dose recorded while pending is reconsidered once infection settles" begin
    # `on_infection_settled!` is what the continuous-time race calls on every
    # intervention straight after stamping an infection time. The household and
    # network suites run the whole path; here each way out of
    # `RingVaccination`'s method is driven directly, and the default is checked
    # to be a no-op so the seam carries the dispatch.
    state = empty_state(BranchingProcess(Poisson(0.0)); rng = StableRNG(5))
    rv = RingVaccination(
        leaky_efficacy = 0.0, post_exposure_efficacy = 1.0, delay_to_immunity = 1.0
    )
    function pending(; vaccinated = true, incubation = 5.0)
        ind = Individual(
            id = 1,
            state = Dict{Symbol, Any}(
                :vaccinated => vaccinated,
                :vaccination_time => 2.0,
                :incubation_period => incubation
            )
        )
        ind.infection_time = 2.0
        return ind
    end

    # Immunity at 3.0 falls between the exposure at 2.0 and the onset at 7.0,
    # and an protection of 1 covers everyone, so the infection ends at 3.0 and
    # never reaches onset.
    aborted = pending()
    EpiBranch.on_infection_settled!(rv, aborted, state, StableRNG(1))
    @test aborted.state[:infection_aborted_time] == 3.0
    @test isnan(onset_time(aborted))

    # Immunity at 3.0 falls after an onset at 2.5, too late to abort anything.
    late = pending(incubation = 0.5)
    EpiBranch.on_infection_settled!(rv, late, state, StableRNG(1))
    @test !haskey(late.state, :infection_aborted_time)

    # No dose on the member: nothing to reconsider.
    undosed = pending(vaccinated = false)
    EpiBranch.on_infection_settled!(rv, undosed, state, StableRNG(1))
    @test !haskey(undosed.state, :infection_aborted_time)

    # A dose with no post-exposure protection returns before its time is read.
    plain = pending()
    EpiBranch.on_infection_settled!(
        RingVaccination(leaky_efficacy = 0.8), plain, state, StableRNG(1)
    )
    @test !haskey(plain.state, :infection_aborted_time)

    # An intervention with no method of its own gets the no-op default, so the
    # engine needs no knowledge of which types take part.
    for iv in (
            Isolation(delay = Dirac(0.0), duration = Inf),
            ContactTracing(OnIsolation(), 1.0, Dirac(0.0), Quarantine(duration = Inf)),
            AppointmentAction(),
        )
        untouched = pending()
        @test EpiBranch.on_infection_settled!(iv, untouched, state, StableRNG(1)) ===
            nothing
        @test !haskey(untouched.state, :infection_aborted_time)
    end

    # A wrapper delegates, so a scheduled dose aborts too. The protection comes
    # from the recorded dose, so a window that has closed does not withdraw it.
    wrapped = pending()
    EpiBranch.on_infection_settled!(
        Scheduled(rv; end_time = 0.0), wrapped, state, StableRNG(1)
    )
    @test wrapped.state[:infection_aborted_time] == 3.0
end

@testset "MassVaccination coverage declines without redrawing" begin
    mv = MassVaccination(leaky_efficacy = 0.9, eligibility_time = 0.0, coverage = 0.5)
    state = empty_state(; rng = StableRNG(3))
    candidates = [Individual(id = i, state = Dict{Symbol, Any}()) for i in 1:200]
    append!(individuals(state), candidates)

    EpiBranch.apply_actions!(mv, state, candidates)
    first_round = Set(ind.id for ind in candidates if is_vaccinated(ind))
    # Half of 200 candidates, up to the sampling noise of a fair coin.
    @test 70 < length(first_round) < 130

    # Asking again does not redraw a coin for anyone who already declined.
    for _ in 1:10
        EpiBranch.apply_actions!(mv, state, candidates)
    end
    @test Set(ind.id for ind in candidates if is_vaccinated(ind)) == first_round

    # Full coverage keeps the previous, deterministic behaviour.
    full = MassVaccination(leaky_efficacy = 0.9, eligibility_time = 0.0)
    full_candidates = [Individual(id = i, state = Dict{Symbol, Any}()) for i in 1:20]
    append!(individuals(state), full_candidates)
    EpiBranch.apply_actions!(full, state, full_candidates)
    @test all(is_vaccinated, full_candidates)

    # No coverage vaccinates nobody.
    none = MassVaccination(leaky_efficacy = 0.9, eligibility_time = 0.0, coverage = 0.0)
    none_candidates = [Individual(id = i, state = Dict{Symbol, Any}()) for i in 1:20]
    append!(individuals(state), none_candidates)
    EpiBranch.apply_actions!(none, state, none_candidates)
    @test !any(is_vaccinated, none_candidates)
end

@testset "An admitted action runs at its own time and may return further actions" begin
    # One offspring, five days after its parent, so the index case's own
    # action, dated day 10, falls after the contact has settled and moved
    # `max_infection_time` on from the day the action was admitted (day 0).
    state = simulate(
        ModelSpec(BranchingProcess(Dirac(1), Dirac(5.0)); interventions = [DeferredCheckIn()]);
        n_initial = 1, max_generations = 1, rng = StableRNG(1)
    )
    index = individuals(state)[1]
    @test index.infection_time == 0.0
    @test index.state[:seen_max_infection_time] == 5.0
    @test index.state[:followed_up]
end

@testset "A settled traced contact's ring dose follows their earliest trace" begin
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
            RingVaccination(; leaky_efficacy = 0.0, dose_delay = 1.0),
        ],
    )
    people = individuals(simulate(model; rng = StableRNG(1)))
    for p in people
        @test get(p.state, :vaccination_time, Inf) ≈ p.state[:trace_time] + 1.0
    end
end

@testset "A dose to a settled traced contact draws no symptom protection" begin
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
                leaky_efficacy = 0.0, disease_efficacy = (symptomatic = 1.0,), dose_delay = 1.0
            ),
        ],
    )
    people = individuals(simulate(model; rng = StableRNG(1)))
    # Person 1 settled before any dose. Their dose draws no symptom protection,
    # which could remove the onset already acted on.
    index = only(filter(p -> p.id == 1, people))
    @test index.state[:vaccinated]
    @test !haskey(index.state, EpiBranch._symptom_protection_key(:default))
    @test index.state[:onset_time] == 0.0
end

@testset "A dose to a settled traced contact leaves their infection and onset untouched" begin
    function household(vaccinate)
        ivs = Any[
            Isolation(; delay = (rng, ind) -> ind.id == 1 ? 20.0 : 2.0, duration = Inf),
            ContactTracing(;
                probability = 1.0, delay = 0.0, eligibility = OnIsolation(),
                action = RecordOnly(), depth = 1
            ),
        ]
        vaccinate && push!(
            ivs,
            RingVaccination(;
                leaky_efficacy = 0.0, post_exposure_efficacy = 1.0, infectiousness_efficacy = 0.5,
                dose_delay = 1.0
            )
        )
        model = ModelSpec(
            HouseholdProcess([3], Exponential(0.001));
            attributes = [clinical_presentation(incubation_period = (rng, ind) -> ind.id == 1 ? 60.0 : 5.0)],
            progression = [Transition(:recovered; from = :infection, delay = 100.0, terminal = true)],
            interventions = ivs,
        )
        return individuals(simulate(model; rng = StableRNG(1)))
    end
    # The contacts isolate and trace person 1 on day 7, well before their
    # day-60 onset. Person 1 settled before any dose. The post-exposure
    # abort must leave their infection and onset as they are without the vaccine.
    plain = only(filter(p -> p.id == 1, household(false)))
    dosed = only(filter(p -> p.id == 1, household(true)))
    @test dosed.state[:vaccinated]
    @test EpiBranch.infection_aborted_time(dosed) == EpiBranch.infection_aborted_time(plain)
    @test dosed.state[:onset_time] == plain.state[:onset_time]
end

@testset "A settled contact's dose comes from their earliest trace, not the earliest dose date" begin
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
            # A long delay after the day-2 trace, a short one after the day-20 trace.
            RingVaccination(;
                leaky_efficacy = 0.0,
                dose_delay = (rng, ind) -> ind.state[:trace_time] < 10.0 ? 30.0 : 1.0
            ),
        ],
    )
    people = individuals(simulate(model; rng = StableRNG(1)))
    person = only(filter(p -> p.id == 2, people))
    @test person.state[:trace_time] ≈ 2.0 atol = 0.1
    @test person.state[:vaccination_time] ≈ person.state[:trace_time] + 30.0
end
