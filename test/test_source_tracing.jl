# `SourceTracing` traces a case back to its own infector, the reverse of
# `ContactTracing`'s forward reach, through the same eligibility/rate/delay/
# action protocol and the same `trace_contacts!` verb, which the race calls
# a second time per case for an intervention declaring `traces_source`.

@testset "SourceTracing trait seams" begin
    @testset "Constructors lower kwargs to trait form" begin
        st = SourceTracing(
            probability = 0.5, delay = Exponential(1.0),
            action = Quarantine(duration = Inf)
        )
        @test st.eligibility isa SymptomaticParent
        @test st.trace_rate isa ConstantRate
        @test st.trace_rate.p == 0.5
        @test st.delay isa Distribution
        @test st.action isa Quarantine

        st2 = SourceTracing(OnSymptomOnset(), 0.7, Exponential(2.0), FlagOnly())
        @test st2.eligibility isa OnSymptomOnset
        @test st2.trace_rate isa ConstantRate
        @test st2.trace_rate.p == 0.7
        @test st2.action isa FlagOnly
    end

    @testset "action is required" begin
        @test_throws UndefKeywordError SourceTracing(
            probability = 1.0, delay = Exponential(1.0)
        )
    end

    @testset "SourceTracing traces backward only; ContactTracing forward only" begin
        st = SourceTracing(
            probability = 1.0, delay = Exponential(1.0),
            action = Quarantine(duration = Inf)
        )
        @test !EpiBranch.traces_contacts(st)
        @test EpiBranch.traces_source(st)
        @test EpiBranch.traces_source(Scheduled(st; start_time = 5.0))

        ct = ContactTracing(
            probability = 1.0, delay = Exponential(1.0),
            action = Quarantine(duration = Inf)
        )
        @test EpiBranch.traces_contacts(ct)
        @test !EpiBranch.traces_source(ct)
    end

    @testset "required_fields mirrors the eligibility, as for ContactTracing" begin
        st = SourceTracing(
            OnLabConfirmation(), 1.0, Exponential(1.0), Quarantine(duration = Inf)
        )
        @test EpiBranch.required_fields(st) == EpiBranch.required_fields(OnLabConfirmation())
    end

    @testset "trace_contacts! quarantines an eligible case's own infector" begin
        st = SourceTracing(TraceEveryone(), 1.0, Dirac(0.0), Quarantine(duration = Inf))
        source = Individual(id = 1)
        case = Individual(id = 2, parent_id = 1)
        # `TraceEveryone`'s default `trigger_time` is the case's own isolation.
        set_isolated!(case, 0.0; release_time = Inf)
        state = SimulationState(
            [source, case], Int[], 1, StableRNG(1), 0, false, nothing, Inf,
            nothing, AbstractClinicalTransition[]
        )
        EpiBranch.trace_contacts!(st, state, case, (source,))
        @test is_traced(source)
        @test is_quarantined(source)
        @test source.state[:source_traced_by] == case.id
        @test source.state[:trace_time] == 0.0
        # The reverse key, `:traced_by`, is `ContactTracing`'s own and is left
        # untouched so `compute_trace_level!`'s invariant (it always names an
        # earlier-infected node) survives combining the two.
        @test !haskey(source.state, :traced_by)
    end

    @testset "An ineligible case never reaches its infector" begin
        # The default eligibility, SymptomaticParent, needs the case isolated;
        # this one never is.
        st = SourceTracing(
            probability = 1.0, delay = Dirac(0.0),
            action = Quarantine(duration = Inf)
        )
        source = Individual(id = 1)
        case = Individual(id = 2, parent_id = 1)
        case.state[:asymptomatic] = false
        state = SimulationState(
            [source, case], Int[], 1, StableRNG(1), 0, false, nothing, Inf,
            nothing, AbstractClinicalTransition[]
        )
        EpiBranch.trace_contacts!(st, state, case, (source,))
        @test !is_traced(source)
    end

    @testset "reset! clears the backward tracing keys" begin
        st = SourceTracing(
            probability = 1.0, delay = Dirac(0.0),
            action = Quarantine(duration = Inf)
        )
        ind = Individual(id = 1)
        ind.state[:traced] = true
        ind.state[:source_traced_by] = 7
        EpiBranch._record_trace_time!(ind, 6.0, :source)
        EpiBranch._apply_trace!(st.action, ind, nothing, 6.0, StableRNG(1), :source)
        EpiBranch.reset!(st, ind)
        @test ind.state[:traced] == false
        @test !haskey(ind.state, :source_traced_by)
        @test !EpiBranch._isolation_in_force(ind)
    end
end

# Records, on `state.scratch`, every case whose own infector was offered to
# it, so the engine wiring can be checked without depending on which contact
# the infector happens to be stored under. The race also calls this
# unconditionally in the ordinary forward role, with `case`'s real contacts
# (see `trace_contacts!`'s docstring), which the id check below ignores.
struct _RecordSource <: AbstractIntervention end
EpiBranch.traces_source(::_RecordSource) = true
function EpiBranch.trace_contacts!(::_RecordSource, state, case, contacts)
    length(contacts) == 1 && only(contacts).id == case.parent_id || return nothing
    push!(get!(Vector{Int}, state.scratch, :_contacts_sizes), length(contacts))
    push!(get!(Set{Int}, state.scratch, :_sources_found), case.id)
    return nothing
end

@testset "The race offers a settled case's own infector" begin
    @testset "Through simulate, including a leaf case with no offspring" begin
        state = simulate(
            ModelSpec(
                BranchingProcess(Poisson(0.8), Exponential(3.0));
                interventions = [_RecordSource()]
            );
            max_cases = 300, max_generations = 10, n_initial = 1, rng = StableRNG(21)
        )
        found = get(state.scratch, :_sources_found, Set{Int}())
        @test all(==(1), state.scratch[:_contacts_sizes])

        children = filter(ind -> ind.parent_id != 0, individuals(state))
        @test !isempty(children)
        for child in children
            @test child.id in found
        end

        # A leaf (no offspring of its own) still triggers the backward call:
        # unlike the forward hooks, it does not depend on the case having made
        # a contact.
        leaves = filter(c -> isempty(c.secondary_case_ids), children)
        @test !isempty(leaves)
        for leaf in leaves
            @test leaf.id in found
        end

        # The index case has no infector, so it never triggers the hook.
        index_case = only(filter(ind -> ind.parent_id == 0, individuals(state)))
        @test index_case.id ∉ found
    end

    @testset "Directly on the race, with no model contact structure at all" begin
        interventions = AbstractIntervention[_RecordSource()]
        rng = StableRNG(5)
        state = empty_state(BranchingProcess(Poisson(1.0), Exponential(1.0)); rng = rng)
        EpiBranch.add_individuals!(state, 3, interventions)
        neighbours = Dict(1 => [2], 2 => [1, 3], 3 => [2])
        targets(inf, st) = (
            (to, Dirac(1.0)) for to in neighbours[inf]
                if !get(individuals(st)[to].state, :infected, false)
        )
        # No `contacts` function is passed: backward tracing needs none, unlike
        # the forward ring walk, since the infector comes straight off the
        # transmission tree rather than the model's own contact structure.
        race!(
            state, [1, 2, 3], rng;
            routes = ((RouteWindow(:one; kernel = Dirac(1.0)), targets),),
            interventions
        )
        found = get(state.scratch, :_sources_found, Set{Int}())
        # Node 1 is the seed (no infector); 2's infector is 1, 3's is 2.
        @test found == Set([2, 3])
    end
end

@testset "SourceTracing blocks a settled infector's own future transmission" begin
    # A mass-action pool has no pairwise structure for `ContactTracing` to act
    # along; `SourceTracing` needs none, since the infector is read off the
    # transmission tree, so this is where its marginal value over `Isolation`
    # alone shows up most clearly. `test_sensitivity` leaves most infectors
    # themselves undetected; their own detected secondary cases find and
    # quarantine them instead.
    N = 500
    prog = [
        Transition(:onset; from = :infection, delay = 0.1),
        Transition(:recovered; from = :infection, delay = Exponential(5.0), terminal = true),
    ]
    isolation = Isolation(
        delay = Exponential(0.5), duration = Inf,
        test_sensitivity = 0.3
    )
    pool = HomogeneousProcess(; transmission_rate = 1.5, population_size = N)
    base = ModelSpec(pool; progression = prog, interventions = [isolation])
    with_source = ModelSpec(
        pool; progression = prog,
        interventions = [
            isolation,
            SourceTracing(
                probability = 1.0, delay = Dirac(0.0),
                action = Quarantine(duration = Inf)
            ),
        ]
    )

    base_mean = mean(
        simulate(base; rng = StableRNG(s), n_initial = 3).cumulative_cases
            for s in 1:30
    )
    source_mean = mean(
        simulate(with_source; rng = StableRNG(s), n_initial = 3).cumulative_cases
            for s in 1:30
    )
    @test source_mean < base_mean

    @test_logs min_level = Base.CoreLogging.Warn simulate(
        with_source; rng = StableRNG(1), n_initial = 3
    )
end

@testset "SourceTracing records the link back to each traced source" begin
    clinical = clinical_presentation(
        incubation_period = LogNormal(1.5, 0.5), prob_asymptomatic = 0.0
    )
    iso = Isolation(delay = Exponential(0.1), duration = Inf)
    st = SourceTracing(
        probability = 1.0, delay = Dirac(0.0),
        action = Quarantine(duration = Inf)
    )
    state = simulate(
        ModelSpec(
            BranchingProcess(Poisson(2.0), Exponential(5.0));
            interventions = [iso, st], attributes = clinical
        );
        max_cases = 200, rng = StableRNG(31)
    )
    traced_sources = filter(
        ind -> haskey(ind.state, :source_traced_by), individuals(state)
    )
    @test !isempty(traced_sources)
    for source in traced_sources
        case = individuals(state)[source.state[:source_traced_by]]
        @test case.parent_id == source.id
    end
end

@testset "ContactTracing and SourceTracing coexist without crossing wires" begin
    clinical = clinical_presentation(
        incubation_period = LogNormal(1.5, 0.5), prob_asymptomatic = 0.0
    )
    iso = Isolation(delay = Exponential(0.5), duration = Inf)
    ct = ContactTracing(
        probability = 1.0, delay = Exponential(0.5),
        action = Quarantine(duration = Inf)
    )
    st = SourceTracing(
        probability = 1.0, delay = Dirac(0.0),
        action = Quarantine(duration = Inf)
    )
    state = simulate(
        ModelSpec(
            BranchingProcess(Poisson(2.0), Exponential(5.0));
            interventions = [iso, ct, st], attributes = clinical
        );
        max_cases = 200, rng = StableRNG(41)
    )

    # `ContactTracing`'s `:traced_by` always names an earlier-infected node,
    # the invariant `compute_trace_level!` relies on; `SourceTracing` never
    # writes it.
    for ind in individuals(state)
        haskey(ind.state, :traced_by) || continue
        tracer = individuals(state)[ind.state[:traced_by]]
        @test tracer.infection_time <= ind.infection_time
    end
    @test compute_trace_level!(state) === state  # must not cycle or error

    # `:source_traced_by` always names a later-infected node: the reverse.
    for ind in individuals(state)
        haskey(ind.state, :source_traced_by) || continue
        tracer = individuals(state)[ind.state[:source_traced_by]]
        @test tracer.infection_time >= ind.infection_time
    end
end

@testset "A source found by SourceTracing is traced forward under OnIsolation" begin
    cp = clinical_presentation(incubation_period = LogNormal(1.0, 0.4))
    bp = BranchingProcess(NegBin(2.0, 0.3), Gamma(4.0, 2.5))
    iso = Isolation(delay = 1.0, duration = Inf, test_sensitivity = 0.5)
    st = SourceTracing(
        probability = 1.0, delay = Dirac(0.0),
        action = Quarantine(duration = Inf)
    )
    ct = ContactTracing(
        probability = 1.0, delay = Dirac(0.0),
        action = Quarantine(duration = Inf), eligibility = OnIsolation()
    )
    spec = ModelSpec(
        bp; interventions = AbstractIntervention[iso, ct, st], attributes = cp
    )
    res = simulate(spec, 1500; max_generations = 2, max_cases = nothing, rng = StableRNG(1))
    found = 0
    traced = 0
    total = 0
    for s in res
        idx = s.individuals[1]
        get(idx.state, :test_positive, true) && continue
        get(idx.state, :source_traced_by, 0) == 0 && continue
        found += 1
        kids = [i for i in s.individuals if i.parent_id == 1]
        total += length(kids)
        traced += count(is_traced, kids)
    end
    @test found > 100
    @test traced == total
end

@testset "Contacts traced forward from a source reach a ring action" begin
    cp = clinical_presentation(incubation_period = LogNormal(1.0, 0.4))
    bp = BranchingProcess(NegBin(2.0, 0.3), Gamma(4.0, 2.5))
    iso = Isolation(delay = 1.0, duration = Inf, test_sensitivity = 0.5)
    st = SourceTracing(
        probability = 1.0, delay = Dirac(0.0),
        action = Quarantine(duration = Inf)
    )
    ct = ContactTracing(
        probability = 1.0, delay = Dirac(0.0),
        action = Quarantine(duration = Inf), eligibility = OnIsolation()
    )
    rv = RingVaccination(leaky_efficacy = 1.0)
    spec = ModelSpec(
        bp; interventions = AbstractIntervention[iso, ct, st, rv], attributes = cp
    )
    res = simulate(spec, 1500; max_generations = 2, max_cases = nothing, rng = StableRNG(1))
    found = 0
    traced = 0
    vaccinated = 0
    for s in res
        idx = s.individuals[1]
        get(idx.state, :test_positive, true) && continue
        get(idx.state, :source_traced_by, 0) == 0 && continue
        found += 1
        kids = filter(is_traced, [i for i in s.individuals if i.parent_id == 1])
        traced += length(kids)
        vaccinated += count(is_vaccinated, kids)
    end
    @test found > 100
    @test traced > 0
    # A contact already infected when the dose arrives stays unvaccinated, so
    # some traced children are not vaccinated. If these contacts missed the
    # action pass, fewer than half would be.
    @test vaccinated > 0.8 * traced
end

@testset "A contact is offered forward tracing from an infector once" begin
    @testset "A second trace of the same contacts draws nothing" begin
        ct = ContactTracing(
            probability = 0.5, delay = Dirac(0.0),
            action = Quarantine(duration = Inf), eligibility = SymptomaticParent()
        )
        n = 4000
        infector = Individual(id = 1)
        infector.infection_time = 0.0
        infector.state[:asymptomatic] = false
        set_isolated!(infector, 1.0; release_time = Inf)
        contacts = [Individual(id = i + 1) for i in 1:n]
        state = SimulationState(
            vcat([infector], contacts), Int[], 0, StableRNG(1), 0, false, nothing, Inf,
            nothing, AbstractClinicalTransition[]
        )
        EpiBranch.trace_contacts!(ct, state, infector, contacts)
        first_share = count(is_traced, contacts) / n
        EpiBranch.trace_contacts!(ct, state, infector, contacts)
        @test count(is_traced, contacts) / n == first_share
        @test 0.45 < first_share < 0.55
    end

    @testset "Contacts of a source-traced infector keep the given probability" begin
        cp = clinical_presentation(incubation_period = LogNormal(1.0, 0.4))
        bp = BranchingProcess(NegBin(2.0, 0.3), Gamma(4.0, 2.5))
        iso = Isolation(delay = 1.0, duration = Inf, test_sensitivity = 0.5)
        st = SourceTracing(
            probability = 1.0, delay = Dirac(0.0),
            action = Quarantine(duration = Inf)
        )
        ct = ContactTracing(
            probability = 0.5, delay = Dirac(0.0),
            action = Quarantine(duration = Inf), eligibility = OnSymptomOnset()
        )
        spec = ModelSpec(
            bp; interventions = AbstractIntervention[iso, ct, st], attributes = cp
        )
        res = simulate(spec, 4000; max_generations = 2, max_cases = nothing, rng = StableRNG(1))
        traced = 0
        total = 0
        for s in res
            idx = s.individuals[1]
            get(idx.state, :source_traced_by, 0) == 0 && continue
            kids = [i for i in s.individuals if i.parent_id == 1]
            total += length(kids)
            traced += count(is_traced, kids)
        end
        # Two independent attempts would trace about 0.6 of them.
        @test traced / total < 0.5
    end
end

struct _NoRemovalAction <: EpiBranch.TraceAction end
function EpiBranch.apply_trace!(::_NoRemovalAction, contact, state, trace_time, rng)
    contact.state[:traced] = true
    return nothing
end
EpiBranch.removes_source(::_NoRemovalAction) = false

struct _OwnWayBackwardRemoval <: AbstractIntervention end
EpiBranch.traces_source(::_OwnWayBackwardRemoval) = true
function EpiBranch.trace_contacts!(::_OwnWayBackwardRemoval, state, case, contacts)
    only(contacts).state[:removed_my_way] = true
    return nothing
end

@testset "Forward tracing from a backward-traced infector is asked of the intervention" begin
    function _source_state()
        infector = Individual(id = 1)
        infector.infection_time = 0.0
        infector.state[:asymptomatic] = false
        case = Individual(id = 2)
        case.infection_time = 3.0
        case.parent_id = 1
        state = SimulationState(
            [infector, case], Int[], 0, StableRNG(1), 0, false, nothing, Inf,
            nothing, AbstractClinicalTransition[]
        )
        return state, infector, case
    end

    @test EpiBranch.removes_source(_OwnWayBackwardRemoval())
    state, infector, case = _source_state()
    found = EpiBranch._trace_source!(state, case, (_OwnWayBackwardRemoval(),))
    @test found === infector
    @test infector.state[:removed_my_way]

    flag = SourceTracing(
        probability = 1.0, delay = Dirac(0.0), action = FlagOnly()
    )
    @test !EpiBranch.removes_source(flag)
    @test !EpiBranch.removes_source(OnRoutes(flag, (:transmission,)))
    state, infector, case = _source_state()
    @test EpiBranch._trace_source!(state, case, (flag,)) === nothing

    failed = SourceTracing(
        probability = 0.0, delay = Dirac(0.0), action = Quarantine(duration = Inf)
    )
    @test EpiBranch.removes_source(failed)
    state, infector, case = _source_state()
    @test EpiBranch._trace_source!(state, case, (failed,)) === nothing
end

@testset "A wrapped built-in backward tracer is read from the state" begin
    function _wrapped_state()
        infector = Individual(id = 1)
        infector.infection_time = 0.0
        infector.state[:asymptomatic] = false
        case = Individual(id = 2)
        case.infection_time = 3.0
        case.parent_id = 1
        set_isolated!(case, 3.0; release_time = Inf)
        state = SimulationState(
            [infector, case], Int[], 0, StableRNG(1), 0, false, nothing, Inf,
            nothing, AbstractClinicalTransition[]
        )
        return state, infector, case
    end
    quarantine = Quarantine(duration = Inf)
    for probability in (1.0, 0.0)
        tracer = Scheduled(
            SourceTracing(
                eligibility = TraceEveryone(), probability = probability,
                delay = Dirac(0.0), action = quarantine
            );
            start_time = 0.0
        )
        state, infector, case = _wrapped_state()
        found = EpiBranch._trace_source!(state, case, (tracer,))
        @test (found === infector) == (probability == 1.0)
    end
end

struct _RenamedWrapper{I <: EpiBranch.AbstractIntervention} <: EpiBranch.InterventionWrapper
    inner::I
end
EpiBranch.wrapped_intervention(w::_RenamedWrapper) = w.inner

@testset "SourceTracing asks its action whether it removes the infector" begin
    st(action) = SourceTracing(probability = 1.0, delay = Dirac(0.0), action = action)
    @test !EpiBranch.removes_source(st(_NoRemovalAction()))
    @test !EpiBranch.removes_source(st(RecordOnly()))
    @test EpiBranch.removes_source(st(Quarantine(duration = Inf)))
    # A tracer's action is also where its traits are looked up.
    @test EpiBranch.trait_components(st(RecordOnly())) == (RecordOnly(),)
    @test EpiBranch.trait_components(Isolation(delay = 0.0, duration = Inf)) == ()
    scheduled = Scheduled(st(RecordOnly()); start_time = 5.0)
    @test EpiBranch.trait_components(scheduled) == (scheduled.intervention,)
    # A wrapper can store its intervention under another name.
    renamed = _RenamedWrapper(scheduled)
    @test EpiBranch.trait_components(renamed) == (scheduled,)
    @test ModelSpec(
        BranchingProcess(Poisson(1.5), Exponential(5.0)); interventions = [renamed]
    ) isa ModelSpec
end
