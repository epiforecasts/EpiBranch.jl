# Seeds rings only from cases with an odd id, timed from isolation by default, so
# a ring member with an even id can extend a ring but never start one.
struct OddIdSeeds <: EpiBranch.TraceEligibility end
EpiBranch.is_eligible(::OddIdSeeds, infector, contact, state) = isodd(infector.id)

# A tracing action written outside the package that removes the contact through
# `set_isolated!` and names no key of its own, as one written before the removal
# seam existed would.
struct SharedKeyQuarantine <: EpiBranch.TraceAction end
function EpiBranch.apply_trace!(::SharedKeyQuarantine, contact, state, trace_time, rng)
    contact.state[:traced] = true
    contact.state[:quarantined] = true
    isfinite(trace_time) && set_isolated!(contact, trace_time; release_time = Inf)
    return nothing
end

# Records its removal and leaves `:quarantined` unset. The record alone blocks
# transmission.
struct UnflaggedQuarantine <: EpiBranch.TraceAction end
function EpiBranch.apply_trace!(::UnflaggedQuarantine, contact, state, trace_time, rng)
    isfinite(trace_time) && set_isolated!(contact, trace_time; release_time = trace_time + 7.0)
    return nothing
end

# One that keeps its own record and names it, which is what the extending guide
# prescribes.
const OWN_QUARANTINE_KEY = :own_quarantine_stretches
struct KeyedQuarantine <: EpiBranch.TraceAction
    duration::Float64
end
function EpiBranch.apply_trace!(q::KeyedQuarantine, contact, state, trace_time, rng)
    contact.state[:traced] = true
    contact.state[:quarantined] = true
    isfinite(trace_time) || return nothing
    EpiBranch.record_removal!(
        contact, trace_time, trace_time + q.duration; key = OWN_QUARANTINE_KEY
    )
    set_isolated!(contact, trace_time; release_time = trace_time + q.duration)
    return nothing
end
EpiBranch.removal_gap_host_times(::KeyedQuarantine) = (OWN_QUARANTINE_KEY,)

# A `TraceAction` that quarantines a traced contact and releases it early if a
# test taken `test_day` days after the trace comes back negative: the worked
# example from the extending guide, exercising `ContactTracing`'s forwarding
# of `intervention_actions` and `on_infection_settled!` to the action it
# holds. The duration recorded at trace time is provisional; the release is
# shortened, once, in `on_infection_settled!`, by which point the contact's
# own infection is known.
const TEST_RELEASE_STRETCHES = :_test_release_stretches
struct TestAndRelease{S} <: EpiBranch.TraceAction
    duration::Float64
    test_day::Float64
    sensitivity::S
end

function EpiBranch.apply_trace!(ta::TestAndRelease, contact, state, trace_time, rng)
    contact.state[:traced] = true
    contact.state[:quarantined] = true
    isfinite(trace_time) || return nothing
    handle = EpiBranch.record_removal!(
        contact, trace_time, trace_time + ta.duration; key = TEST_RELEASE_STRETCHES
    )
    contact.state[:_release_handle] = handle
    return nothing
end
EpiBranch.removal_gap_host_times(::TestAndRelease) = (TEST_RELEASE_STRETCHES,)

function EpiBranch.intervention_actions(ta::TestAndRelease, state, candidates)
    actions = EpiBranch.InterventionAction[]
    for ind in candidates
        haskey(ind.state, :_release_handle) || continue
        get(ind.state, :_test_claimed, false) && continue
        test_time = ind.state[:trace_time] + ta.test_day
        claim! = function (person, at, st)
            person.state[:_test_claimed] = true
            person.state[:_test_time] = at
            return nothing
        end
        push!(
            actions,
            EpiBranch.InterventionAction(ind, test_time, (p, at, st) -> nothing; claim!)
        )
    end
    return actions
end
EpiBranch.capacity_key(::TestAndRelease) = :_test_claimed
EpiBranch.capacity_time_key(::TestAndRelease) = :_test_time
EpiBranch.discovers_actions(::TestAndRelease) = true

function EpiBranch.on_infection_settled!(ta::TestAndRelease, ind, state, rng)
    get(ind.state, :_test_claimed, false) || return nothing
    handle = get(ind.state, :_release_handle, nothing)
    handle === nothing && return nothing
    sens = EpiBranch.sample_value(ta.sensitivity, rng, ind)
    negative = !is_infected(ind) || rand(rng) >= sens
    negative && EpiBranch.revise_removal!(ind, handle; release = ind.state[:_test_time])
    return nothing
end

# Traces every case, but from a NaN trigger time when the infector has an even id:
# a custom trigger time that says nothing about when tracing started.
struct NaNForEvenIds <: EpiBranch.TraceEligibility end
function EpiBranch.trigger_time(::NaNForEvenIds, infector, state)
    return iseven(infector.id) ? NaN : EpiBranch.isolation_time(infector)
end

# Custom TraceEligibility used by the user-extension test below.
struct WithinChain <: EpiBranch.TraceEligibility end
function EpiBranch.is_eligible(::WithinChain, infector, contact, state)
    return infector.chain_id == contact.chain_id
end

@testset "ContactTracing trait seams" begin
    clinical = clinical_presentation(
        incubation_period = LogNormal(1.5, 0.5),
        prob_asymptomatic = 0.0
    )

    @testset "Default constructor lowers kwargs to trait form" begin
        ct = ContactTracing(
            probability = 0.5, delay = Exponential(1.0),
            action = Quarantine(duration = Inf)
        )
        @test ct.eligibility isa SymptomaticParent
        @test ct.trace_rate isa ConstantRate
        @test ct.trace_rate.p == 0.5
        @test ct.delay isa Distribution
        @test ct.action isa Quarantine
    end

    @testset "Default ContactTracing reproduces existing behaviour" begin
        # Tracing on isolated symptomatic parents, with quarantine.
        rng = StableRNG(42)
        iso = Isolation(delay = Exponential(1.0), duration = Inf)
        ct = ContactTracing(
            probability = 1.0, delay = Exponential(0.5),
            action = Quarantine(duration = Inf)
        )
        state = simulate(
            ModelSpec(
                BranchingProcess(Poisson(2.0), Exponential(5.0));
                interventions = [iso, ct], attributes = clinical
            );
            max_cases = 50, rng = rng
        )
        # At least one traced contact should be quarantined.
        @test any(get(ind.state, :quarantined, false) for ind in individuals(state))
    end

    @testset "Probability and delay take a number, a distribution or a function" begin
        rng = StableRNG(1)
        infector = Individual(id = 1)
        calls = Ref(0)
        per_case = (r, ind) -> (calls[] += 1; 2.0 * ind.id)
        ct = ContactTracing(
            probability = (r, ind) -> 1.0, delay = per_case,
            action = FlagOnly()
        )
        @test EpiBranch.traces(ct.trace_rate, infector, nothing, nothing, rng)
        @test EpiBranch.sample_value(ct.delay, rng, infector) == 2.0
        @test calls[] == 1
        st = SourceTracing(
            OnSymptomOnset(), Beta(2, 2), 3, FlagOnly()
        )
        @test EpiBranch.sample_value(st.delay, rng, infector) == 3.0
        @test 0 <= mean(
                EpiBranch.traces(st.trace_rate, infector, nothing, nothing, rng) for _ in 1:2000
            ) <= 1
    end

    @testset "Custom TraceEligibility trait integrates via constructor" begin
        # User-defined eligibility slots in by type. We check the
        # struct accepts the custom trait and exposes it on the
        # intervention without any further hook changes.
        ct = ContactTracing(
            WithinChain(), ConstantRate(0.5),
            Exponential(1.0), Quarantine(duration = Inf)
        )
        @test ct.eligibility isa WithinChain
        @test EpiBranch.is_eligible(
            ct.eligibility,
            Individual(id = 1, chain_id = 7),
            Individual(id = 2, chain_id = 7, parent_id = 1),
            nothing
        )
        @test !EpiBranch.is_eligible(
            ct.eligibility,
            Individual(id = 1, chain_id = 7),
            Individual(id = 2, chain_id = 8, parent_id = 1),
            nothing
        )
    end

    @testset "is_eligible and trigger_time are public" begin
        if VERSION >= v"1.11"
            @test Base.ispublic(EpiBranch, :is_eligible)
            @test Base.ispublic(EpiBranch, :trigger_time)
        else
            @info "Skipping Base.ispublic check on Julia $VERSION"
            @test_skip true
        end
    end

    @testset "extension hooks the guides name are public" begin
        if VERSION >= v"1.11"
            for n in (
                    :keep_active, :traces, :apply_trace!,
                    :capacity_key, :capacity_time_key, :held_until, :held_for,
                    :refused_action, :InterventionWrapper, :draw_offspring,
                    :offspring_law_unchanged, :has_single_type_law, :lazily_populate!,
                    :draw_protection, :blocked_probability, :immunity_delay,
                    :disease_protection, :dose_label, :HostImmunity, :AbortedInfection,
                )
                @test Base.ispublic(EpiBranch, n)
            end
        else
            @test_skip true
        end
    end

    @testset "Stacked tracing keeps the earliest trace time" begin
        # A contact reached by two tracing systems was reached when the
        # first of them got there, so the recorded trace time must not
        # depend on the order the interventions sit in the stack.
        iso = Isolation(delay = Exponential(1.0), duration = Inf)
        fast = ContactTracing(
            probability = 1.0,
            delay = Dirac(0.5), action = FlagOnly()
        )
        slow = ContactTracing(
            probability = 1.0,
            delay = Dirac(20.0), action = FlagOnly()
        )

        # Each tracer draws its own delay, so the two stack orders consume the
        # rng differently and their runs diverge, so the check is within a
        # run: every traced contact has the fast system's lag from its
        # infector's isolation, whichever order the stack is in.
        function trace_lags(stack)
            state = simulate(
                ModelSpec(
                    BranchingProcess(Poisson(2.0), Exponential(5.0));
                    interventions = stack, attributes = clinical
                );
                max_cases = 50, rng = StableRNG(9)
            )
            by_id = Dict(ind.id => ind for ind in individuals(state))
            [
                ind.state[:trace_time] - isolation_time(by_id[ind.state[:traced_by]])
                    for ind in individuals(state) if is_traced(ind)
            ]
        end

        for stack in ([iso, fast, slow], [iso, slow, fast])
            lags = trace_lags(stack)
            @test !isempty(lags)  # otherwise the test is vacuous
            @test all(≈(0.5), lags)
        end
    end

    @testset "A NaN trace time is never recorded" begin
        # A trigger time can be NaN, and `min` propagates NaN, so such a
        # time must not be written at all.
        iso = Isolation(delay = Exponential(1.0), duration = Inf)
        ct = ContactTracing(NaNForEvenIds(), 1.0, Exponential(1.0), Quarantine(duration = Inf))
        state = simulate(
            ModelSpec(
                BranchingProcess(Poisson(3.0), Exponential(5.0));
                interventions = [iso, ct], attributes = clinical
            );
            max_cases = 300, rng = StableRNG(11)
        )
        traced = filter(is_traced, individuals(state))
        @test !isempty(traced)  # otherwise the test is vacuous
        # Some trace time has to have been skipped, or this proves nothing.
        @test any(ind -> !haskey(ind.state, :trace_time), traced)
        for ind in traced
            @test !isnan(get(ind.state, :trace_time, 0.0))
            # Nor does a NaN reach the isolation the trace would have set.
            @test !isnan(isolation_time(ind))
        end
    end
end

@testset "ContactTracing ring depth" begin
    # All cases symptomatic, so an infected case always seeds a ring.
    clinical = clinical_presentation(
        incubation_period = LogNormal(1.5, 0.5), prob_asymptomatic = 0.0
    )

    @testset "depth defaults to 1" begin
        @test ContactTracing(
            OnSymptomOnset(), 1.0, Exponential(0.5), Quarantine(duration = Inf)
        ).depth == 1
        @test ContactTracing(
            probability = 1.0,
            delay = Exponential(0.5), action = Quarantine(duration = Inf)
        ).depth == 1
    end

    @testset "depth is settable through every constructor" begin
        @test ContactTracing(
            OnSymptomOnset(), 1.0, Exponential(0.5), Quarantine(duration = Inf); depth = 2
        ).depth == 2
        @test ContactTracing(
            probability = 1.0, delay = Exponential(0.5),
            action = Quarantine(duration = Inf), depth = 3
        ).depth == 3
        @test ContactTracing(
            OnSymptomOnset(), ConstantRate(1.0),
            Exponential(0.5), Quarantine(duration = Inf); depth = 2
        ).depth == 2
    end

    @testset "a missing action is rejected" begin
        @test_throws ArgumentError ContactTracing(
            probability = 1.0, delay = Exponential(0.5)
        )
    end

    @testset "depth below 1 is rejected" begin
        @test_throws ArgumentError ContactTracing(
            OnSymptomOnset(), 1.0, Exponential(0.5), Quarantine(duration = Inf); depth = 0
        )
        @test_throws ArgumentError ContactTracing(
            probability = 1.0, delay = Exponential(0.5),
            action = Quarantine(duration = Inf), depth = -1
        )
        @test_throws ArgumentError ContactTracing(
            OnSymptomOnset(), ConstantRate(1.0),
            Exponential(0.5), Quarantine(duration = Inf); depth = 0
        )
    end

    # Offspring-as-ring with susceptibility 0.5: each case has four
    # contacts, about half of which go uninfected. That uninfected fringe
    # is what a level-2 ring has to reach past.
    attrs = [clinical, transmission_traits(susceptibility = 0.5)]
    opts = (; n_initial = 3, max_generations = 4)

    @testset "a never-reached ring member does not extend the ring" begin
        # With imperfect testing some seeding cases never isolate, so the
        # default trigger gives their contacts an infinite trace time: never
        # reached. That time is recorded, so a ring member that cannot seed
        # its own ring extends the ring only at a finite time when it was
        # itself reached at a finite time, whatever its own isolation.
        iso = Isolation(
            delay = Exponential(1.0),
            test_sensitivity = 0.5, duration = Inf
        )
        ct = ContactTracing(OddIdSeeds(), 1.0, Exponential(0.5), Quarantine(duration = Inf); depth = 2)
        checked = 0
        for s in 1:20
            state = simulate(
                ModelSpec(
                    BranchingProcess(Dirac(4), Exponential(5.0));
                    interventions = [iso, ct], attributes = attrs
                );
                opts..., rng = StableRNG(s)
            )
            for ind in individuals(state)
                t = get(ind.state, :trace_time, Inf)
                (is_traced(ind) && isfinite(t)) || continue
                tracer = individuals(state)[ind.state[:traced_by]]
                isodd(tracer.id) && continue
                checked += 1
                @test isfinite(get(tracer.state, :trace_time, Inf))
            end
        end
        @test checked > 0
    end

    @testset "depth 1 traces direct contacts only; the fringe does not grow" begin
        ct = ContactTracing(
            OnSymptomOnset(), 1.0, Exponential(0.5), Quarantine(duration = Inf); depth = 1
        )
        state = simulate(
            ModelSpec(
                BranchingProcess(Dirac(4), Exponential(5.0));
                interventions = [ct], attributes = attrs
            );
            opts..., rng = StableRNG(1)
        )
        # No uninfected contact ever generated contacts of its own.
        for ind in individuals(state)
            ind.parent_id == 0 && continue
            parent = individuals(state)[ind.parent_id]
            @test is_infected(parent)
        end
    end

    @testset "depth 2 reaches contacts-of-contacts past the uninfected fringe" begin
        ct1 = ContactTracing(
            OnSymptomOnset(), 1.0, Exponential(0.5), Quarantine(duration = Inf); depth = 1
        )
        ct2 = ContactTracing(
            OnSymptomOnset(), 1.0, Exponential(0.5), Quarantine(duration = Inf); depth = 2
        )
        s1 = simulate(
            ModelSpec(
                BranchingProcess(Dirac(4), Exponential(5.0));
                interventions = [ct1], attributes = attrs
            );
            opts..., rng = StableRNG(1)
        )
        s2 = simulate(
            ModelSpec(
                BranchingProcess(Dirac(4), Exponential(5.0));
                interventions = [ct2], attributes = attrs
            );
            opts..., rng = StableRNG(1)
        )

        # The uninfected fringe now grows its own contacts: more nodes.
        @test length(individuals(s2)) > length(individuals(s1))

        # Some traced contact has an uninfected parent: a contact-of-
        # contact the ring could only reach by growing past the fringe.
        reached = false
        for ind in individuals(s2)
            ind.parent_id == 0 && continue
            parent = individuals(s2)[ind.parent_id]
            if !is_infected(parent) && is_traced(ind)
                reached = true
            end
            # An uninfected source never infects its contacts.
            is_infected(parent) || @test !is_infected(ind)
        end
        @test reached
    end

    @testset "the ring is bounded by depth" begin
        # depth 2: a contact two hops from any infected case (its parent
        # is an uninfected ring member) carries no remaining budget, so
        # the ring stops there rather than running away.
        ct = ContactTracing(
            OnSymptomOnset(), 1.0, Exponential(0.5), Quarantine(duration = Inf); depth = 2
        )
        state = simulate(
            ModelSpec(
                BranchingProcess(Dirac(4), Exponential(5.0));
                interventions = [ct], attributes = attrs
            );
            n_initial = 3, max_generations = 6, rng = StableRNG(7)
        )
        for ind in individuals(state)
            ind.parent_id == 0 && continue
            parent = individuals(state)[ind.parent_id]
            # A contact of an uninfected ring member is the outer edge:
            # its own ring budget is exhausted.
            if !is_infected(parent) && is_traced(ind)
                @test get(ind.state, :_ring_remaining, 0) == 0
            end
        end
        @test state.cumulative_cases >= 1
    end

    @testset "RingVaccination vaccinates the depth-2 ring" begin
        ct = ContactTracing(
            OnSymptomOnset(), 1.0, Exponential(0.5), Quarantine(duration = Inf); depth = 2
        )
        rv = RingVaccination(leaky_efficacy = 0.9)
        state = simulate(
            ModelSpec(
                BranchingProcess(Dirac(4), Exponential(5.0));
                interventions = [ct, rv], attributes = attrs
            );
            opts..., rng = StableRNG(3)
        )
        # At least one vaccinated contact sits past the fringe (its parent
        # was never infected): the level-2 ring delivered doses there.
        outer_vaccinated = false
        for ind in individuals(state)
            ind.parent_id == 0 && continue
            parent = individuals(state)[ind.parent_id]
            if !is_infected(parent) && is_vaccinated(ind)
                outer_vaccinated = true
            end
        end
        @test outer_vaccinated
    end
end

@testset "traced_by and compute_trace_level!" begin
    @testset "compute_trace_level! walks traced_by back to the index" begin
        mini(inds) = SimulationState(
            inds, Int[], 0, StableRNG(1), 0, false, nothing, Inf, nothing,
            AbstractClinicalTransition[]
        )

        # 1 (seed) ← 2 ← 3 ; 1 ← 4 ; 5 never traced.
        inds = [Individual(id = i) for i in 1:5]
        inds[2].state[:traced_by] = 1
        inds[3].state[:traced_by] = 2
        inds[4].state[:traced_by] = 1
        state = mini(inds)
        @test compute_trace_level!(state) === state
        @test inds[1].state[:trace_level] == 0       # anchor: untraced but referenced
        @test inds[2].state[:trace_level] == 1
        @test inds[3].state[:trace_level] == 2
        @test inds[4].state[:trace_level] == 1
        @test !haskey(inds[5].state, :trace_level)   # never traced, never an anchor

        # A defensive cycle must terminate rather than recurse forever.
        cyc = [Individual(id = i) for i in 1:2]
        cyc[1].state[:traced_by] = 2
        cyc[2].state[:traced_by] = 1
        @test compute_trace_level!(mini(cyc)) isa SimulationState
    end

    @testset "the level is the distance to the nearest index case" begin
        mini(inds) = SimulationState(
            inds, Int[], 0, StableRNG(1), 0, false, nothing, Inf, nothing,
            AbstractClinicalTransition[]
        )
        # 1 → 2 → 3 → 4, and 1 → 4 directly; 4 was last reached through 3, so
        # following that single tracer would give 3. A second index case, 6,
        # reaches 5 and, through it, 3.
        inds = [Individual(id = i) for i in 1:6]
        inds[2].state[:tracers] = [1]
        inds[3].state[:tracers] = [2, 5]
        inds[4].state[:tracers] = [1, 3]
        inds[5].state[:tracers] = [6]
        inds[2].state[:traced_by] = 1
        inds[3].state[:traced_by] = 2
        inds[4].state[:traced_by] = 3
        inds[5].state[:traced_by] = 6
        compute_trace_level!(mini(inds))
        @test [get(ind.state, :trace_level, missing) for ind in inds] ==
            [0, 1, 2, 1, 1, 0]
    end

    @testset "every tracer is recorded and traced_by is the earliest" begin
        ind = Individual(id = 9)
        EpiBranch._record_tracer!(ind, 3, 5.0)
        ind.state[:trace_time] = 5.0
        EpiBranch._record_tracer!(ind, 4, 2.0)
        ind.state[:trace_time] = 2.0
        EpiBranch._record_tracer!(ind, 3, 8.0)
        EpiBranch._record_tracer!(ind, 7, 2.0)
        @test ind.state[:tracers] == [3, 4, 7]
        @test ind.state[:traced_by] == 4
    end

    @testset "batch overload stamps every state" begin
        mini(inds) = SimulationState(
            inds, Int[], 0, StableRNG(1), 0, false, nothing, Inf, nothing,
            AbstractClinicalTransition[]
        )
        a = [Individual(id = i) for i in 1:2]
        a[2].state[:traced_by] = 1
        b = [Individual(id = i) for i in 1:2]
        b[2].state[:traced_by] = 1
        states = [mini(a), mini(b)]
        @test compute_trace_level!(states) === states
        @test a[2].state[:trace_level] == 1
        @test b[2].state[:trace_level] == 1
    end

    @testset "reset! clears traced_by and trace_level" begin
        ct = ContactTracing(
            probability = 1.0,
            delay = Exponential(1.0), action = Quarantine(duration = Inf)
        )
        ind = Individual(id = 1)
        ind.state[:traced] = true
        ind.state[:traced_by] = 7
        ind.state[:tracers] = [7]
        ind.state[:trace_level] = 2
        ind.state[:_ring_propagated] = true
        # An isolation in force but never recorded as a detection is still an
        # isolation this trace brought about, so the reset lifts it.
        EpiBranch._record_trace_time!(ind, 6.0, :contact)
        EpiBranch._apply_trace!(ct.action, ind, nothing, 6.0, StableRNG(1), :contact)
        ind.state[:_isolation_unrecorded] = true
        EpiBranch.reset!(ct, ind)
        @test ind.state[:traced] == false
        @test !haskey(ind.state, :traced_by)
        @test !haskey(ind.state, :tracers)
        @test !haskey(ind.state, :trace_level)
        @test !haskey(ind.state, :_ring_propagated)
        @test isolation_time(ind) == Inf
        @test !EpiBranch._isolation_in_force(ind)
    end

    @testset "a trace with no arrival time quarantines nobody" begin
        # The default `trigger_time` is the infector's recorded isolation, so
        # an infector eligible on other grounds and never isolated gives `Inf`.
        # The trace still reaches the contact — it is pending, not refused —
        # but an isolation at `Inf` would remove it from nothing while
        # reporting it as isolated and detected.
        ct = ContactTracing(TraceEveryone(), 1.0, Dirac(0.0), Quarantine(duration = Inf))
        infector = Individual(id = 1)
        infector.state[:infected] = true
        contact = Individual(id = 2)
        state = SimulationState(
            [infector, contact], Int[], 1, StableRNG(1), 0, false, nothing, Inf,
            nothing, AbstractClinicalTransition[]
        )
        EpiBranch._trace_pair!(ct, state, infector, contact, StableRNG(1), EpiBranch.InterventionAction[])
        @test is_traced(contact)
        @test contact.state[:trace_time] == Inf
        @test !EpiBranch._isolation_in_force(contact)
        @test !is_isolated(contact)

        # A standing isolation already in force is the other arm of
        # `apply_trace!` (`min` against the trace time, rather than setting it
        # outright). `min(standing, NaN)` would poison that value with a
        # NaN trigger as well as an unreached `Inf` one, so the standing
        # isolation must survive either trace untouched.
        for unreachable in (NaN, Inf)
            standing = Individual(id = 3)
            set_isolated!(standing, 4.0; release_time = Inf)
            EpiBranch.apply_trace!(
                Quarantine(duration = Inf), standing, state, unreachable, StableRNG(1)
            )
            @test is_traced(standing)
            @test isolation_time(standing) == 4.0
            @test !EpiBranch._isolation_unrecorded(standing)
            @test is_isolated(standing)        # a recorded isolation stays one

            # An unrecorded standing isolation stays unrecorded.
            unrecorded = Individual(id = 4)
            set_isolated!(unrecorded, 4.0; release_time = Inf, unrecorded = true)
            EpiBranch.apply_trace!(
                Quarantine(duration = Inf), unrecorded, state, unreachable, StableRNG(1)
            )
            @test is_traced(unrecorded)
            @test isolation_time(unrecorded) == 4.0
            @test EpiBranch._isolation_unrecorded(unrecorded)
            @test !is_isolated(unrecorded)
        end
    end

    @testset "trace_level lines up with the ring on a tree sim" begin
        clinical = clinical_presentation(
            incubation_period = LogNormal(1.5, 0.5), prob_asymptomatic = 0.0
        )
        attrs = [clinical, transmission_traits(susceptibility = 0.5)]
        ct = ContactTracing(
            OnSymptomOnset(), 1.0, Exponential(0.5), Quarantine(duration = Inf); depth = 2
        )
        state = simulate(
            ModelSpec(
                BranchingProcess(Dirac(4), Exponential(5.0));
                interventions = [ct], attributes = attrs
            );
            n_initial = 3, max_generations = 4, rng = StableRNG(1)
        )

        # Every traced node records the infector it was traced from; on a
        # branching process that is its (final) parent.
        for ind in individuals(state)
            is_traced(ind) || continue
            @test get(ind.state, :traced_by, nothing) == ind.parent_id
        end

        compute_trace_level!(state)
        levels = collect(
            skipmissing(
                get(ind.state, :trace_level, missing) for ind in individuals(state)
            )
        )
        @test 0 in levels        # the index/anchor
        @test 1 in levels        # directly traced contacts
        @test 2 in levels        # contacts-of-contacts (the depth-2 reach)
        # Every traced node carries a positive level; only the anchor is 0.
        for ind in individuals(state)
            is_traced(ind) || continue
            @test get(ind.state, :trace_level, 0) >= 1
        end

        # It flows into the linelist automatically.
        df = linelist(state)
        @test :traced_by in propertynames(df)
        @test :trace_level in propertynames(df)
    end
end

@testset "A tracing action's own removal record is what tracing reads" begin
    ct_shared = ContactTracing(TraceEveryone(), 1.0, Dirac(0.0), SharedKeyQuarantine())
    ct_keyed = ContactTracing(TraceEveryone(), 1.0, Dirac(0.0), KeyedQuarantine(7.0))

    # An action naming no key removes the contact through `set_isolated!`, and
    # the window closes where that removal starts, as it did before the removal
    # seam existed. It blocks per contact from there too.
    shared = Individual(id = 1)
    EpiBranch.apply_trace!(SharedKeyQuarantine(), shared, nothing, 4.0, StableRNG(1))
    @test isempty(EpiBranch.removal_gap_host_times(ct_shared))
    @test EpiBranch.infectious_removal_time(ct_shared, shared) == 4.0
    shared_risk = only(
        EpiBranch.competing_risk(ct_shared, shared, Individual(id = 9), nothing)
    )
    @test (shared_risk.event_time, shared_risk.release_time) == (4.0, Inf)

    # One naming its own key has both halves of the seam read that key, so the
    # stretches the likelihood takes out are the ones the simulator blocked.
    keyed = Individual(id = 2)
    EpiBranch.apply_trace!(KeyedQuarantine(7.0), keyed, nothing, 4.0, StableRNG(1))
    @test EpiBranch.removal_gap_host_times(ct_keyed) == (OWN_QUARANTINE_KEY,)
    risks = EpiBranch.competing_risk(ct_keyed, keyed, Individual(id = 10), nothing)
    @test [(r.event_time, r.release_time) for r in risks] == [(4.0, 11.0)]
    # Its removal releases, so the window stays open for the rest of the period.
    @test EpiBranch.infectious_removal_time(ct_keyed, keyed) == Inf

    # A contact no trace reached is removed by neither.
    untouched = Individual(id = 3)
    @test EpiBranch.infectious_removal_time(ct_shared, untouched) == Inf
    @test EpiBranch.infectious_removal_time(ct_keyed, untouched) == Inf
    @test EpiBranch.competing_risk(ct_keyed, untouched, Individual(id = 11), nothing) ===
        nothing

    # The removal alone blocks, whether or not the action sets `:quarantined`.
    ct_unflagged = ContactTracing(TraceEveryone(), 1.0, Dirac(0.0), UnflaggedQuarantine())
    unflagged = Individual(id = 4)
    EpiBranch.apply_trace!(UnflaggedQuarantine(), unflagged, nothing, 4.0, StableRNG(1))
    @test !is_quarantined(unflagged)
    unflagged_risk = only(
        EpiBranch.competing_risk(ct_unflagged, unflagged, Individual(id = 12), nothing)
    )
    @test (unflagged_risk.event_time, unflagged_risk.release_time) == (4.0, 11.0)
end

@testset "A TraceAction can follow a contact up and release it once settled" begin
    # The infector is traced from its own onset, so tracing (and the duration
    # this records) happens the moment the infector settles, at its own
    # infection time. The contact's generation time is far shorter than the
    # trace delay, so the contact is already infected before any of that: the
    # ordering the issue reports.
    clinical = clinical_presentation(incubation_period = Dirac(1.0), prob_asymptomatic = 0.0)
    build(sensitivity) = ModelSpec(
        BranchingProcess(Dirac(1), Dirac(0.01));
        interventions = [
            ContactTracing(
                OnSymptomOnset(), 1.0, Dirac(2.0), TestAndRelease(14.0, 3.0, sensitivity)
            ),
        ],
        attributes = clinical
    )

    @testset "the duration is recorded before the contact's own infection is known" begin
        state = simulate(build(0.0); n_initial = 1, max_generations = 1, rng = StableRNG(1))
        contact = individuals(state)[2]
        @test is_infected(contact)
        @test contact.state[:trace_time] == 3.0
        @test contact.infection_time < contact.state[:trace_time]
    end

    @testset "a false negative releases early" begin
        state = simulate(build(0.0); n_initial = 1, max_generations = 1, rng = StableRNG(1))
        contact = individuals(state)[2]
        @test EpiBranch.removal_stretches(contact, TEST_RELEASE_STRETCHES) == [(3.0, 6.0)]
    end

    @testset "a true positive leaves the full duration standing" begin
        state = simulate(build(1.0); n_initial = 1, max_generations = 1, rng = StableRNG(1))
        contact = individuals(state)[2]
        @test EpiBranch.removal_stretches(contact, TEST_RELEASE_STRETCHES) == [(3.0, 17.0)]
    end
end

@testset "ContactTracing discovers actions only when its action does" begin
    # `intervention_actions(ct::ContactTracing, ...)` always forwards to
    # `ct.action`, so discovery must check what the action itself overrides
    # rather than trust that the forwarding method merely exists; otherwise
    # a `Quarantine` or `FlagOnly` contact tracer, which proposes nothing,
    # would still pay the race's per-settled-case action-discovery cost.
    plain = ContactTracing(OnSymptomOnset(), 1.0, Dirac(2.0), Quarantine(14.0))
    flagged = ContactTracing(OnSymptomOnset(), 1.0, Dirac(2.0), FlagOnly())
    following_up = ContactTracing(
        OnSymptomOnset(), 1.0, Dirac(2.0), TestAndRelease(14.0, 3.0, 0.0)
    )
    @test !EpiBranch.discovers_actions(plain)
    @test !EpiBranch.discovers_actions(flagged)
    @test EpiBranch.discovers_actions(following_up)

    # The same distinction must survive a `CapacityConstrained` wrapping the
    # tracer: it has its own `intervention_actions` method too, so asking it
    # directly must not credit every wrapped `ContactTracing` regardless of
    # whether its action proposes anything.
    @test !EpiBranch.discovers_actions(CapacityConstrained(plain; budget_per_period = 1.0))
    @test EpiBranch.discovers_actions(
        CapacityConstrained(following_up; budget_per_period = 1.0)
    )
end

@testset "Scheduled tracing is judged at the trace's own time" begin
    clinical = clinical_presentation(incubation_period = Dirac(1.0))
    bp = BranchingProcess(Dirac(2), Dirac(2.0))
    traced_count(state) = count(is_traced, individuals(state))

    @testset "FlagOnly before start_time traces nobody" begin
        for action in (FlagOnly(), Quarantine(duration = Inf))
            ct = ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.0), action)
            state = simulate(
                ModelSpec(bp; interventions = [Scheduled(ct; start_time = 1.0e6)], attributes = clinical);
                max_generations = 3, rng = StableRNG(1)
            )
            @test traced_count(state) == 0
            @test all(ind -> !haskey(ind.state, :_traced_isolation_time), individuals(state))
        end
    end

    @testset "A trace inside the window still stands" begin
        ct = ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.0), FlagOnly())
        state = simulate(
            ModelSpec(bp; interventions = [Scheduled(ct; start_time = 0.0)], attributes = clinical);
            max_generations = 3, rng = StableRNG(1)
        )
        @test traced_count(state) > 0
    end

    @testset "Isolation is not pulled forward by an out-of-window trace" begin
        ct = ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.0), FlagOnly())
        iso = Isolation(delay = Dirac(100.0), duration = Inf)
        state = simulate(
            ModelSpec(
                bp; interventions = [iso, Scheduled(ct; start_time = 1.0e6)], attributes = clinical
            );
            max_generations = 3, rng = StableRNG(1)
        )
        for ind in filter(is_infected, individuals(state))
            isfinite(isolation_time(ind)) || continue
            @test isolation_time(ind) >= onset_time(ind) + 100.0
        end
    end

    @testset "Resetting one tracer leaves the other's records" begin
        ind = Individual(id = 1)
        ind.state[:traced] = false
        ind.state[:quarantined] = false
        EpiBranch._apply_trace!(
            Quarantine(duration = Inf), ind, nothing, 1.0, StableRNG(1), :contact
        )
        EpiBranch._record_trace_time!(ind, 1.0, :contact)
        EpiBranch._apply_trace!(
            Quarantine(duration = Inf), ind, nothing, 3.0, StableRNG(1), :source
        )
        EpiBranch._record_trace_time!(ind, 3.0, :source)
        @test length(ind.state[:_quarantine_removal_handles]) == 2
        EpiBranch._reset_traced!(ind, :contact)
        @test length(ind.state[:_quarantine_removal_handles]) == 1
        @test ind.state[:traced]
        @test ind.state[:quarantined]
        @test isolation_time(ind) == 3.0
        EpiBranch._reset_traced!(ind, :source)
        @test !haskey(ind.state, :_quarantine_removal_handles)
        @test !ind.state[:traced]
        @test !isfinite(isolation_time(ind))
    end
end

@testset "A trace rule may return an integer draw" begin
    struct IntegerDrawRate <: EpiBranch.TraceRate
        p::Float64
    end
    EpiBranch.traces(r::IntegerDrawRate, infector, contact, state, rng) =
        Int(rand(rng) < r.p)

    @testset "ConstantRate draws as rand(rng) < p" begin
        for seed in 1:200
            @test EpiBranch.traces(ConstantRate(0.4), nothing, nothing, nothing, StableRNG(seed)) ==
                (rand(StableRNG(seed)) < 0.4)
        end
    end

    clinical = clinical_presentation(incubation_period = Dirac(1.0))
    bp = BranchingProcess(Poisson(2.0), Exponential(3.0))
    iso = Isolation(delay = Exponential(1.0), duration = Inf)
    traced_ids(state) = [ind.id for ind in individuals(state) if is_traced(ind)]
    function run_with(rate, wrap)
        ct = ContactTracing(
            OnSymptomOnset(), rate, Dirac(0.5), Quarantine(duration = Inf)
        )
        return simulate(
            ModelSpec(bp; interventions = [iso, wrap(ct)], attributes = clinical);
            max_cases = 80, rng = StableRNG(7)
        )
    end

    wrappers = [
        "plain" => identity,
        "Scheduled" => ct -> Scheduled(ct; start_time = 0.0),
        "CapacityConstrained" => ct -> CapacityConstrained(ct; budget_per_period = 2.0),
    ]
    for (name, wrap) in wrappers
        @testset "$name admits the same traces as a Bool draw" begin
            a = run_with(ConstantRate(0.6), wrap)
            b = run_with(IntegerDrawRate(0.6), wrap)
            @test !isempty(traced_ids(a))
            @test traced_ids(a) == traced_ids(b)
            @test [isolation_time(i) for i in individuals(a)] ==
                [isolation_time(i) for i in individuals(b)]
        end
    end
end

@testset "a Dirac delay in an intervention sets the state number type" begin
    ct = ContactTracing(OnSymptomOnset(), 1.0, Dirac(2.0), Quarantine(1.0))
    state = EpiBranch.new_state(
        BranchingProcess(Dirac(1), Dirac(0.01)), AbstractClinicalTransition[],
        clinical_presentation(incubation_period = Dirac(1.0), prob_asymptomatic = 0.0),
        StableRNG(1); interventions = AbstractIntervention[ct]
    )
    @test state isa EpiBranch.SimulationState
    @test EpiBranch._param_time_type(Dirac(2.0)) === Float64
end

@testset "FlagOnly follow_up limits isolation through a trace" begin
    function isolated_gaps(follow_up)
        spec = ModelSpec(
            NetworkProcess([[mod1(i - 1, 400), mod1(i + 1, 400)] for i in 1:400], Exponential(40.0); from = :onset, until = (:recovered,));
            progression = [
                Transition(:onset; from = :infection, delay = Gamma(2, 3)),
                Transition(:recovered; from = :onset, delay = Gamma(2, 30), terminal = true),
            ],
            interventions = [
                ContactTracing(OnSymptomOnset(), 1.0, Dirac(3.0), FlagOnly(; follow_up)),
                Isolation(delay = 0.0, duration = Inf, test_sensitivity = 0.0),
            ]
        )
        gaps = Float64[]
        traced = 0
        for seed in 1:4
            state = simulate(spec; n_initial = 5, rng = StableRNG(seed))
            inds = [i for i in state.individuals if isfinite(i.infection_time)]
            # A contact named by more than one case is followed from each
            # trace, so the gap is taken from the latest trace before the onset
            # that isolated them.
            for i in inds
                is_isolated(i) || continue
                flags = [w[1] for w in i.state[:_traced_isolation_windows] if w[1] <= i.state[:isolation_time]]
                push!(gaps, i.state[:isolation_time] - maximum(flags))
            end
            traced += count(is_traced, inds)
        end
        return gaps, traced
    end

    @test FlagOnly().follow_up == Inf
    @test_throws ArgumentError FlagOnly(follow_up = -1.0)

    open_gaps, _ = isolated_gaps(Inf)
    @test any(>(21), open_gaps)
    limited_gaps, limited_traced = isolated_gaps(21.0)
    @test !isempty(limited_gaps)
    @test all(<=(21), limited_gaps)
    # The trace stays on record for contacts it no longer isolates.
    @test limited_traced > length(limited_gaps)
end

@testset "A contact flagged twice is isolated through the flag covering their onset" begin
    ind = Individual(id = 1)
    EpiBranch.flag_for_isolation!(ind, 10.0; until = 31.0)
    EpiBranch.flag_for_isolation!(ind, 50.0; until = 71.0)
    @test EpiBranch._traced_isolation_at(ind, 40.0) == 50.0
    @test EpiBranch._traced_isolation_at(ind, 20.0) == 20.0
    @test EpiBranch._traced_isolation_at(ind, 80.0) == Inf
end

@testset "The flag accessors report the earliest time and the latest limit" begin
    ind = Individual(id = 1)
    @test EpiBranch.traced_isolation_until(ind) == Inf
    EpiBranch.flag_for_isolation!(ind, 10.0; until = 31.0)
    EpiBranch.flag_for_isolation!(ind, 50.0; until = 71.0)
    @test EpiBranch.traced_isolation_time(ind) == 10.0
    @test EpiBranch.traced_isolation_until(ind) == 71.0
end

@testset "FlagOnly probability and delay" begin
    function followed_gaps(action)
        n = 400
        spec = ModelSpec(
            NetworkProcess([[mod1(i - 1, n), mod1(i + 1, n)] for i in 1:n], Exponential(10.0); from = :onset, until = (:recovered,));
            progression = [
                Transition(:onset; from = :infection, delay = Gamma(2, 3)),
                Transition(:recovered; from = :onset, delay = Gamma(2, 30), terminal = true),
            ],
            interventions = [
                ContactTracing(OnSymptomOnset(), 1.0, Dirac(2.0), action),
                Isolation(delay = 0.0, duration = Inf, test_sensitivity = 0.0),
            ]
        )
        state = simulate(spec; n_initial = 5, rng = StableRNG(1))
        inds = [i for i in state.individuals if isfinite(i.infection_time)]
        gaps = [
            i.state[:isolation_time] - max(EpiBranch._recorded_event_time(i, :onset), i.state[:trace_time])
                for i in inds if is_isolated(i) && is_traced(i)
        ]
        return gaps, count(is_traced, inds)
    end

    @test FlagOnly().probability == 1.0
    @test FlagOnly().delay == 0.0

    base, base_traced = followed_gaps(FlagOnly())
    @test !isempty(base)
    @test all(==(0.0), base)

    delayed, _ = followed_gaps(FlagOnly(delay = 3.0))
    @test !isempty(delayed)
    @test all(≈(3.0), delayed)

    fn_delayed, _ = followed_gaps(FlagOnly(delay = (rng, ind) -> 2.0))
    @test all(≈(2.0), fn_delayed)

    thinned, traced = followed_gaps(FlagOnly(probability = 0.5))
    # The two outbreaks differ in size, so the share followed is compared.
    @test 0 < length(thinned) / traced < length(base) / base_traced
    @test traced > length(thinned)
    none, _ = followed_gaps(FlagOnly(probability = 0.0))
    @test isempty(none)

    @test_throws ArgumentError followed_gaps(FlagOnly(delay = -1.0))
end

@testset "A flag's delay is added after the onset" begin
    ind = Individual(id = 1)
    EpiBranch.flag_for_isolation!(ind, 10.0; until = 31.0, delay = 4.0)
    @test EpiBranch._traced_isolation_at(ind, 20.0) == 24.0
    @test EpiBranch._traced_isolation_at(ind, 5.0) == 14.0
    @test EpiBranch._traced_isolation_at(ind, 40.0) == Inf
end
