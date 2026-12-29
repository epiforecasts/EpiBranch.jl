using Distributions
using Random
using StableRNGs
using Statistics

# A person with partial protection: a block no hazard can be listed for.
struct PartialBlock <: EpiBranch.AbstractIntervention end
EpiBranch.has_competing_risk(::PartialBlock) = true
EpiBranch.competing_risk(::PartialBlock, parent, contact, state) =
    Risk(block_probability = 0.5)

# People no contact can infect. Contacts with them are recorded and traced all the same.
struct Immune <: EpiBranch.AbstractIntervention end
is_immune(ind) = ind.id % 3 == 0
EpiBranch.has_competing_risk(::Immune) = true
EpiBranch.standing_block(::Immune) = true
EpiBranch.competing_risk(::Immune, parent, contact, state) =
    is_immune(contact) ? Risk(event_time = -Inf, block_probability = 1.0) : nothing
# The same from time `at` on.
struct ProtectedFrom <: EpiBranch.AbstractIntervention
    at::Float64
end
EpiBranch.has_competing_risk(::ProtectedFrom) = true
EpiBranch.standing_block(::ProtectedFrom) = true
EpiBranch.competing_risk(p::ProtectedFrom, parent, contact, state) =
    is_immune(contact) ? Risk(event_time = p.at, block_probability = 1.0) : nothing
# The same, and counts how often it is asked.
struct CountsListings <: EpiBranch.AbstractIntervention
    asked::Base.RefValue{Int}
    at::Float64
end
EpiBranch.has_competing_risk(::CountsListings) = true
EpiBranch.standing_block(::CountsListings) = true
function EpiBranch.competing_risk(c::CountsListings, parent, contact, state)
    c.asked[] += 1
    return EpiBranch.competing_risk(ProtectedFrom(c.at), parent, contact, state)
end
# Protects a person from the time a tracer reaches them.
struct ProtectsTraced <: EpiBranch.AbstractIntervention end
EpiBranch.has_competing_risk(::ProtectsTraced) = true
EpiBranch.standing_block(::ProtectsTraced) = true
EpiBranch.competing_risk(::ProtectsTraced, parent, contact, state) = Risk(
    event_time = get(contact.state, :trace_time, Inf), block_probability = 1.0
)
# The same model without that protection. Stepped with it, people who have met cases without
# being infected can be infected from the pause on, and their later contacts do not stand.
exposed(model) = ModelSpec(
    model; interventions = filter(iv -> !(iv isa Immune), model.interventions)
)

# Passes on the first `n` contacts of a case.
struct FirstContacts{I} <: EpiBranch.InterventionWrapper
    intervention::I
    n::Int
end
function EpiBranch.trace_contacts!(w::FirstContacts, state, infector, contacts, not_before)
    n = min(w.n, length(contacts))
    return EpiBranch.trace_contacts!(
        w.intervention, state, infector, contacts[1:n], not_before[1:n]
    )
end
# Traces nobody once there have been `n` cases.
struct EarlyTracing{I} <: EpiBranch.InterventionWrapper
    intervention::I
    n::Int
end
function EpiBranch.trace_contacts!(w::EarlyTracing, state, infector, contacts, not_before)
    state.cumulative_cases < w.n || return nothing
    return EpiBranch.trace_contacts!(w.intervention, state, infector, contacts, not_before)
end
# Notes each contact it passes on: whether from a member of a ring, its root, and the pair.
struct NotesOffers{I} <: EpiBranch.InterventionWrapper
    intervention::I
    offers::Vector{Tuple{Bool, Int, Int, Int}}
end
function EpiBranch.trace_contacts!(w::NotesOffers, state, infector, contacts, not_before)
    root = get(infector.state, :_walk_origin, infector.id)
    for contact in contacts
        push!(w.offers, (EpiBranch.is_ring_hop(infector), root, infector.id, contact.id))
    end
    return EpiBranch.trace_contacts!(w.intervention, state, infector, contacts, not_before)
end
# Notes how many cases there were when each contact was passed on, and the pair.
struct NotesCases{I} <: EpiBranch.InterventionWrapper
    intervention::I
    offers::Vector{NTuple{3, Int}}
end
function EpiBranch.trace_contacts!(w::NotesCases, state, infector, contacts, not_before)
    append!(w.offers, [(state.cumulative_cases, infector.id, c.id) for c in contacts])
    return EpiBranch.trace_contacts!(w.intervention, state, infector, contacts, not_before)
end
# Finds the pairs whose ids add up to a multiple of `k`.
struct FixedPairs <: EpiBranch.TraceRate
    k::Int
end
EpiBranch.traces(r::FixedPairs, infector, contact, state, rng) =
    (infector.id + contact.id) % r.k == 0

# Isolates a contact the first time it is traced, and never again.
struct OnceOnly <: EpiBranch.TraceAction end
EpiBranch.capacity_key(::OnceOnly) = :once
function EpiBranch.apply_trace!(::OnceOnly, contact, state, trace_time, rng)
    haskey(contact.state, :once) && return nothing
    contact.state[:once] = true
    contact.state[:traced] = true
    set_isolated!(contact, trace_time; release_time = Inf)
    return nothing
end

# Counts how often it ran for a person, and blocks no contact.
struct CountRuns <: EpiBranch.TraceAction end
function EpiBranch.apply_trace!(::CountRuns, contact, state, trace_time, rng)
    contact.state[:runs] = get(contact.state, :runs, 0) + 1
    contact.state[:traced] = true
    return nothing
end

# Traces every other contact 0.4 days after it, with no use of the built-in tracers.
struct OutsideTracer{A} <: EpiBranch.AbstractIntervention
    action::A
end
EpiBranch.traces_contacts(::OutsideTracer) = true
EpiBranch.initialise_individual!(::OutsideTracer, ind, state) = nothing
function EpiBranch.trace_contacts!(o::OutsideTracer, state, infector, contacts, not_before)
    actions = EpiBranch.InterventionAction[]
    for (contact, t) in zip(contacts, not_before)
        (contact.id != infector.id && isodd(contact.id)) || continue
        push!(
            actions, EpiBranch.InterventionAction(
                contact, max(infector.infection_time, t) + 0.4,
                (ind, at, st) -> EpiBranch.apply_trace!(o.action, ind, st, at, st.rng)
            )
        )
    end
    EpiBranch.admit_trace_actions!(o, state, actions)
    return nothing
end

# Protects everyone with an even id 0.1 days after a case, which nobody knows beforehand.
struct Shield <: EpiBranch.AbstractIntervention end
EpiBranch.proposes_actions(::Shield) = true
EpiBranch.has_competing_risk(::Shield) = true
EpiBranch.standing_block(::Shield) = true
EpiBranch.competing_risk(::Shield, parent, contact, state) =
    Risk(event_time = get(contact.state, :shielded, Inf), block_probability = 1.0)
function EpiBranch.intervention_actions(::Shield, state, candidates)
    at = maximum(ind.infection_time for ind in candidates if is_infected(ind)) + 0.1
    return [
        EpiBranch.InterventionAction(
            ind, at, (person, t, st) -> get!(person.state, :shielded, t)
        ) for ind in individuals(state) if iseven(ind.id)
    ]
end

# Traces every other contact 0.1 days after it and writes the trace itself, in full or
# with `apply_trace!`. It stops at `until`.
struct OwnTimeTracer <: EpiBranch.AbstractIntervention
    apply::Bool
    until::Float64
end
EpiBranch.traces_contacts(::OwnTimeTracer) = true
EpiBranch.initialise_individual!(::OwnTimeTracer, ind, state) = nothing
function EpiBranch.trace_contacts!(o::OwnTimeTracer, state, infector, contacts, not_before)
    for (contact, t) in zip(contacts, not_before)
        (contact.id != infector.id && isodd(contact.id)) || continue
        at = max(infector.infection_time, t) + 0.1
        at <= o.until || continue
        contact.state[:trace_time] = min(get(contact.state, :trace_time, Inf), at)
        o.apply ? EpiBranch.apply_trace!(RecordOnly(), contact, state, at, state.rng) :
            (contact.state[:traced] = true)
    end
    return nothing
end

@testset "continue_with_infections! on a network" begin
    recover(d) = [Transition(:recovered; from = :infection, delay = d, terminal = true)]
    group_of(ind) = ind.id <= 30 ? :a : :b
    band(n, w) = [[j for j in 1:n if j != i && abs(i - j) <= w] for i in 1:n]

    @testset "counts, times and infectors" begin
        model = ModelSpec(
            NetworkProcess(band(60, 3), Exponential(5.0)); progression = recover(8.0)
        )
        for seed in 1:5
            state = simulate(model; n_initial = 3, max_time = 4.0, rng = StableRNG(seed))
            before = copy(linelist(state).id)
            levels = continue_with_infections!(
                model, state, Dict(:a => 3, :b => 2); max_time = 6.0, group = group_of
            )
            @test state.cumulative_cases == length(before) + 5
            reference = copy(state)
            EpiBranch._reconcile_sellke_bookkeeping!(reference, state.extinct)
            @test (
                state.cumulative_cases, state.max_infection_time, state.current_generation,
                state.group_cases,
            ) == (
                reference.cumulative_cases, reference.max_infection_time,
                reference.current_generation, reference.group_cases,
            )
            new = filter(ind -> is_infected(ind) && ind.id ∉ before, individuals(state))
            @test count(ind -> group_of(ind) == :a, new) == 3
            @test count(ind -> group_of(ind) == :b, new) == 2
            @test all(ind -> 4.0 < ind.infection_time <= 6.0, new)
            for ind in new
                parent = individuals(state)[ind.parent_id]
                @test parent.infection_time < ind.infection_time
                @test ind.id in model.process.adjacency[parent.id]
            end
            @test all(>(0), values(levels.level))
            @test state.continuation.max_time == 6.0
            @test simulate(model, state; max_time = 9.0).cumulative_cases >=
                length(before) + 5
        end
    end

    @testset "a person infected in the step infects later in it" begin
        # On a path 1 - 2 - 3 with only person 1 infected, person 3 can be
        # reached only through person 2.
        model = ModelSpec(
            NetworkProcess([[2], [1, 3], [2]], Exponential(1.0));
            progression = recover(100.0)
        )
        state = simulate(model; initial_cases = [1], max_time = 0.001, rng = StableRNG(1))
        continue_with_infections!(
            model, state, Dict(:all => 2); max_time = 5.0, group = ind -> :all
        )
        people = individuals(state)
        @test people[2].parent_id == 1
        @test people[3].parent_id == 2
        @test people[2].infection_time < people[3].infection_time <= 5.0
    end

    @testset "a mass-action model with contact tracing continues" begin
        tracing = ModelSpec(
            HomogeneousProcess(transmission_rate = 1.5, population_size = 200);
            attributes = clinical_presentation(incubation_period = 2.0),
            progression = recover(6.0),
            interventions = [
                ContactTracing(probability = 0.5, delay = 1.0, action = Quarantine(duration = 14.0)),
            ]
        )
        state = simulate(tracing; max_time = 3.0, n_initial = 3, rng = StableRNG(1))
        before = Set(ind.id for ind in individuals(state))
        levels = continue_with_infections!(
            tracing, state, Dict(:all => 2); max_time = 4.0, group = ind -> :all
        )
        @test levels.level[:all] > 0
        route = state.continuation.rts[1][2]
        for ind in individuals(state)
            is_infected(ind) && ind.id ∉ before || continue
            kept = get(route.kept, ind.parent_id, ())
            @test any(c -> c[1] == ind.id && c[2] <= 4.0, kept)
        end
        @test state.continuation.max_time == 4.0

        # A step in which nobody was infected leaves nothing to trace.
        state = simulate(tracing; max_time = 3.0, n_initial = 3, rng = StableRNG(1))
        infected = Set(ind.id for ind in individuals(state) if is_infected(ind))
        none = @NamedTuple{id::Int, time::Float64, infector::Int}[]
        continue_with_infections!(tracing, state, none; max_time = 3.4)
        @test Set(ind.id for ind in individuals(state) if is_infected(ind)) == infected
        @test state.continuation.max_time == 3.4
    end

    @testset "every trace after a step comes from a contact that happened" begin
        # Cases have their onset at infection and are traced with probability 1 after `delay`
        # days, so the contacts on record give the trace time of everyone.
        function expected(state, delay)
            people = individuals(state)
            times = Dict{Int, Float64}()
            for (from, contacts) in state.continuation.rts[1][2].kept, (id, t) in contacts
                from == id && continue
                t = max(people[from].infection_time, t) + delay
                times[id] = min(get(times, id, Inf), t)
            end
            return [get(times, ind.id, Inf) for ind in people]
        end
        recorded(state) = [get(ind.state, :trace_time, Inf) for ind in individuals(state)]
        spec(delay, action, others...) = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.5, population_size = 40);
            attributes = clinical_presentation(incubation_period = 0.0),
            progression = recover(6.0),
            interventions = [others..., ContactTracing(OnSymptomOnset(), 1.0, delay, action)]
        )
        step!(model, state) = continue_with_infections!(
            exposed(model), state, Dict(:all => 4); max_time = 2.0, group = ind -> :all
        )
        for action in (FlagOnly(follow_up = 21.0), Quarantine(duration = Inf)),
                delay in (0.1, 0.5), others in ((), (Immune(),))
            model = spec(Dirac(delay), action, others...)
            for seed in 1:15
                state = simulate(model; n_initial = 3, max_time = 1.0, rng = StableRNG(seed))
                cases = Set(i.id for i in individuals(state) if is_infected(i))
                step!(model, state)
                # Later contacts stand only with people already infected at the pause.
                @test all(Iterators.flatten(values(state.continuation.rts[1][2].kept))) do (id, t)
                    t <= 2.0 || id in cases
                end
                @test recorded(state) ≈ expected(state, delay)
                # No isolation flag is left by a trace that was withdrawn.
                @test all(individuals(state)) do ind
                    is_traced(ind) || EpiBranch.traced_isolation_time(ind) == Inf
                end
                simulate(model, state; max_time = 3.0)
                state.continuation === nothing || @test recorded(state) ≈ expected(state, delay)
            end
        end
        # With a random delay, a trace made by the pause stands and no other is moved before it.
        # Every flagged case is isolated by the time of its trace.
        model = spec(
            Exponential(1.0), FlagOnly(follow_up = 21.0), Isolation(delay = 5.0, duration = Inf)
        )
        for seed in 1:120
            state = simulate(model; n_initial = 3, max_time = 2.0, rng = StableRNG(seed))
            state.continuation === nothing && continue
            before = recorded(state)
            continue_with_infections!(
                exposed(model), state, Dict(:all => 2); max_time = 2.5, group = ind -> :all
            )
            after = recorded(state)
            @test all(b <= 2.0 ? a == b : a > 2.0 for (a, b) in zip(after, before))
            @test all(individuals(state)) do ind
                t = max(ind.infection_time, get(ind.state, :trace_time, Inf))
                !is_infected(ind) || isolation_time(ind) <= t
            end
        end
    end

    @testset "a step keeps the ring traces of contacts that happened" begin
        # Ring traces through asymptomatic members, who start no ring of their own.
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.4, population_size = 60);
            attributes = clinical_presentation(incubation_period = 0.0, prob_asymptomatic = 0.5),
            progression = recover(6.0),
            interventions = [ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.5), FlagOnly(); depth = 2)]
        )
        trace(ind) = get(ind.state, :trace_time, Inf)
        found = 0
        for seed in 1:60
            state = simulate(model; n_initial = 4, max_time = 1.5, rng = StableRNG(seed))
            state.continuation === nothing && continue
            people = individuals(state)
            ring = Dict{Int, Float64}()
            for (from, contacts) in state.continuation.rts[1][2].kept, (id, t) in contacts
                (from != id && t <= 1.5 && is_asymptomatic(people[from])) || continue
                trace(people[from]) <= 1.5 || continue
                get(people[id].state, :traced_by, 0) == from && (ring[id] = trace(people[id]))
            end
            continue_with_infections!(
                model, state, Dict(:all => 1); max_time = 1.6, group = ind -> :all
            )
            found += length(ring)
            @test all(((id, t),) -> trace(individuals(state)[id]) <= t, ring)
        end
        @test found > 0
    end

    @testset "a trace that had arrived by the pause stands" begin
        # Whether a trace flags the person is random, so a trace made again could change it.
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.7, population_size = 40);
            attributes = clinical_presentation(incubation_period = 0.0),
            progression = recover(6.0),
            interventions = [
                ContactTracing(
                    OnSymptomOnset(), 1.0, Dirac(0.1), FlagOnly(follow_up = 21.0, probability = 0.5)
                ),
            ]
        )
        flagged = 0
        arrived(ind) = filter(w -> w[1] <= 1.0, get(ind.state, :_traced_isolation_windows, []))
        for seed in 1:20
            state = simulate(model; n_initial = 4, max_time = 1.0, rng = StableRNG(seed))
            state.continuation === nothing && continue
            before = map(copy ∘ arrived, individuals(state))
            flagged += count(!isempty, before)
            continue_with_infections!(
                model, state, Dict(:all => 1); max_time = 1.1, group = ind -> :all
            )
            @test map(arrived, individuals(state)) == before
        end
        @test flagged > 0
    end

    @testset "traces made before a step under changed, rebuilt or lapsed tracing" begin
        trace(ind) = get(ind.state, :trace_time, Inf)
        spec(iv) = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.5, population_size = 40);
            attributes = clinical_presentation(incubation_period = 0.0),
            progression = recover(6.0), interventions = [iv]
        )
        quarantine = Quarantine(duration = Inf)
        tracing(probability, delay, action = quarantine) =
            ContactTracing(OnSymptomOnset(), probability, delay, action)
        uneven() = DiscreteNonParametric([0.3, 0.5], [0.5, 0.5])
        few_cases = Scheduled(tracing(1.0, Dirac(0.4)), state -> state.cumulative_cases < 8)
        for (first_model, second_model) in (
                spec(tracing(1.0, Dirac(0.4))) => spec(tracing(0.8, Dirac(0.4))),
                spec(tracing(1.0, Dirac(0.4))) => spec(tracing(1.0, Dirac(0.2))),
                spec(tracing(1.0, Dirac(0.4))) => spec(tracing(1.0, Dirac(0.4), FlagOnly())),
                spec(tracing(1.0, uneven())) => spec(tracing(1.0, uneven())),
                spec(few_cases) => spec(few_cases),
            )
            kept = 0
            for seed in 1:100
                state = simulate(
                    first_model; n_initial = 3, max_time = 1.5, rng = StableRNG(hash(seed))
                )
                state.continuation === nothing && continue
                # A condition that can lapse is accepted only once it has.
                few_cases in EpiBranch.interventions(second_model) &&
                    state.cumulative_cases < 8 && continue
                happened = Dict{Int, Tuple{Float64, Float64}}()
                for (from, contacts) in state.continuation.rts[1][2].kept, (id, t) in contacts
                    ind = individuals(state)[id]
                    t <= 1.5 && get(ind.state, :traced_by, 0) == from &&
                        (happened[id] = (trace(ind), isolation_time(ind)))
                end
                continue_with_infections!(
                    second_model, state, Dict(:all => 0); max_time = 1.6, group = ind -> :all
                )
                kept += length(happened)
                @test all(happened) do (id, times)
                    ind = individuals(state)[id]
                    (trace(ind), isolation_time(ind)) == times
                end
            end
            @test kept > 0
        end
    end

    @testset "a step brings back no trace that failed or was refused before the pause" begin
        spec(iv) = ModelSpec(
            HomogeneousProcess(transmission_rate = 1.0, population_size = 40);
            attributes = clinical_presentation(incubation_period = 0.0),
            progression = recover(6.0), interventions = [iv, Immune()]
        )
        rule = OnSymptomOnset()
        quarantine = Quarantine(duration = Inf)
        tracing(probability) = ContactTracing(rule, probability, Dirac(0.4), quarantine)
        refused = 0
        for seed in 1:200
            # The new tracing succeeds always, and the old failed half the time.
            old, new = spec(tracing(0.5)), spec(tracing(1.0))
            state = simulate(old; n_initial = 3, max_time = 1.5, rng = StableRNG(hash(seed)))
            if state.continuation !== nothing
                untraced = Set(i.id for i in individuals(state) if !is_traced(i))
                continue_with_infections!(
                    exposed(new), state, Dict(:all => 0); max_time = 1.6, group = ind -> :all
                )
                @test all(id -> !is_traced(individuals(state)[id]), untraced)
            end
            # Traces that arrive before the schedule starts are refused.
            late = spec(Scheduled(tracing(1.0); start_time = 1.0))
            state = simulate(late; n_initial = 3, max_time = 1.5, rng = StableRNG(hash(seed)))
            state.continuation === nothing && continue
            continue_with_infections!(
                exposed(late), state, Dict(:all => 1); max_time = 1.6, group = ind -> :all
            )
            @test all(ind -> get(ind.state, :trace_time, Inf) >= 1.0, individuals(state))
            refused += any(values(state.continuation.rts[1][2].kept)) do contacts
                any(c -> 0.0 < c[2] + 0.4 < 1.0, contacts)
            end
        end
        @test refused > 0
    end

    @testset "a step changes nothing about the people already infected" begin
        quarantine = Quarantine(duration = Inf)
        follow_up = FlagOnly(probability = 0.5, delay = Exponential(1.0))
        tracing(action; depth = 1, rule = OnSymptomOnset()) =
            ContactTracing(rule, 0.8, Exponential(0.5), action; depth)
        isolation = Isolation(delay = 5.0, duration = Inf)
        flags(ind) = something(EpiBranch._isolation_flags(ind), ())
        for interventions in (
                [tracing(quarantine)], [isolation, tracing(follow_up)],
                [isolation, tracing(follow_up; depth = 2)],
                [tracing(quarantine; rule = OnSymptomOnset() & !PreviouslyTraced())],
                [HeldCapacity(tracing(quarantine); capacity = 5, hold = 2.0)],
            )
            model = ModelSpec(
                HomogeneousProcess(transmission_rate = 0.7, population_size = 40);
                attributes = clinical_presentation(
                    incubation_period = 0.0, prob_asymptomatic = 0.3
                ),
                progression = recover(6.0), interventions = [interventions; Immune()]
            )
            recorded(ind) = (
                is_traced(ind), get(ind.state, :trace_time, Inf), is_quarantined(ind),
                isolation_time(ind), get(ind.state, :_ring_remaining, 0), collect(flags(ind)),
            )
            withdrawn = 0
            for seed in 1:100
                state = simulate(model; n_initial = 3, max_time = 1.5, rng = StableRNG(hash(seed)))
                state.continuation === nothing && continue
                before = Dict(i.id => recorded(i) for i in individuals(state))
                cases = [i.id for i in individuals(state) if is_infected(i)]
                contacts = deepcopy(state.continuation.rts[1][2].kept)
                continue_with_infections!(
                    exposed(model), state, Dict(:all => 0); max_time = 1.6, group = ind -> :all
                )
                people = individuals(state)
                @test all(id -> isequal(recorded(people[id]), before[id]), cases)
                kept = state.continuation.rts[1][2].kept
                @test all(contacts) do (from, reached)
                    all(c -> c in kept[from] || !(c[2] <= 1.5 || c[1] in cases), reached)
                end
                # The follow-up of a trace that stands is not drawn again. A ring can
                # reach a contact that its root no longer traces, which is a new trace.
                last(interventions) isa ContactTracing && last(interventions).depth > 1 ||
                    @test all(people) do ind
                    all(f -> any(isequal(f), before[ind.id][6]), flags(ind))
                end
                withdrawn += count(i -> before[i.id][1] && !is_traced(i), people)
            end
            @test withdrawn > 0
        end
    end

    @testset "a trace stands under the wrapper it was made under" begin
        tracing = ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.4), Quarantine(duration = Inf))
        few(state) = state.cumulative_cases < 8
        for (first_model, second_model) in (
                HeldCapacity(tracing; capacity = 0) => HeldCapacity(tracing; capacity = 1000),
                CapacityConstrained(tracing; budget_per_period = 0) =>
                    CapacityConstrained(tracing; budget_per_period = 1000),
                Scheduled(tracing; start_time = 100.0) => tracing,
                # Only runs in which the condition of these has lapsed are stepped.
                CapacityConstrained(Scheduled(tracing, few); budget_per_period = 1000) =>
                    CapacityConstrained(Scheduled(tracing, few); budget_per_period = 1000),
                HeldCapacity(Scheduled(tracing, few); capacity = 1000) =>
                    HeldCapacity(Scheduled(tracing, few); capacity = 1000),
            )
            lapses = !(first_model isa Scheduled) && first_model.intervention isa Scheduled
            spec(iv) = ModelSpec(
                HomogeneousProcess(transmission_rate = 1.5, population_size = 40);
                attributes = clinical_presentation(incubation_period = 0.0),
                progression = recover(6.0), interventions = [iv, Immune()]
            )
            checked = 0
            for seed in 1:200
                state = simulate(
                    spec(first_model); n_initial = 3, max_time = 0.8, rng = StableRNG(hash(seed))
                )
                state.continuation === nothing && continue
                simulate(spec(second_model), state; max_time = 1.5)
                state.continuation === nothing && continue
                lapses && few(state) && continue
                happened = Set(
                    id for (from, contacts) in state.continuation.rts[1][2].kept
                        for (id, t) in contacts
                        if from != id && t <= 1.5 && is_quarantined(individuals(state)[id]) &&
                        # The first model admits no trace where the two differ.
                        (first_model === second_model || individuals(state)[from].infection_time > 0.8)
                )
                checked += count(id -> is_immune(individuals(state)[id]), happened)
                # A later step drops a trace that is not on record as in its schedule.
                in_schedule(state) = Set(
                    (id, r.via, r.from, r.trace_time)
                        for (id, records) in EpiBranch._trace_log(state).records
                        for r in records if r.hit && r.in_schedule && r.not_before <= 1.5
                )
                before = in_schedule(state)
                continue_with_infections!(
                    exposed(spec(second_model)), state, Dict(:all => 0); max_time = 1.6, group = ind -> :all
                )
                @test all(id -> is_quarantined(individuals(state)[id]), happened)
                @test issubset(before, in_schedule(state))
            end
            @test checked > 0
        end
    end

    @testset "a trace a schedule refused does not stand alone after a step" begin
        # A trace that arrives after the end stands only beside an earlier one.
        tracing(action) = ContactTracing(OnSymptomOnset(), 1.0, Exponential(1.0), action)
        quarantine = Scheduled(tracing(Quarantine(duration = Inf)); end_time = 2.0)
        for wrapped in (
                HeldCapacity(quarantine; capacity = 1000),
                CapacityConstrained(quarantine; budget_per_period = 1000),
                Scheduled(tracing(FlagOnly()); end_time = 2.0),
            )
            model = ModelSpec(
                HomogeneousProcess(transmission_rate = 0.8, population_size = 8);
                attributes = clinical_presentation(incubation_period = 0.0),
                progression = recover(6.0), interventions = [wrapped, Immune()]
            )
            trace(ind) = get(ind.state, :trace_time, Inf)
            alone = 0
            for seed in 1:4000
                state = simulate(model; n_initial = 3, max_time = 1.5, rng = StableRNG(hash(seed)))
                state.continuation === nothing && continue
                # A step cannot place infections by a case whose quarantine may lapse.
                any(i -> is_infected(i) && is_quarantined(i), individuals(state)) && continue
                late = [
                    id for (id, records) in EpiBranch._trace_log(state).records
                        if any(r -> r.hit && r.not_before <= 1.5 && r.trace_time > 2.0, records) &&
                        !is_infected(individuals(state)[id])
                ]
                continue_with_infections!(
                    exposed(model), state, Dict(:all => 0); max_time = 1.6, group = ind -> :all
                )
                @test all(individuals(state)) do ind
                    trace(ind) <= 2.0 || !is_traced(ind) && !is_quarantined(ind)
                end
                alone += count(id -> !is_traced(individuals(state)[id]), late)
            end
            @test alone > 0
        end
    end

    @testset "a withdrawn quarantine leaves no trace that rested on it" begin
        quarantine = Quarantine(duration = Inf)
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.5, population_size = 40);
            attributes = clinical_presentation(incubation_period = 0.0),
            progression = recover(6.0),
            interventions = [
                ContactTracing(OnSymptomOnset(), 0.5, Dirac(0.4), quarantine),
                ContactTracing(OnIsolation(), 1.0, Dirac(0.1), quarantine),
            ]
        )
        for seed in 1:150
            state = simulate(model; n_initial = 3, max_time = 1.0, rng = StableRNG(hash(seed)))
            state.continuation === nothing && continue
            continue_with_infections!(
                model, state, Dict(:all => 3); max_time = 2.0, group = ind -> :all
            )
            @test all(individuals(state)) do ind
                is_traced(ind) == is_quarantined(ind) == isfinite(get(ind.state, :trace_time, Inf))
            end
        end
    end

    @testset "a ring grows to the contacts of its members on both sides of the pause" begin
        # Half the cases are asymptomatic. Their contacts are traced only through a ring.
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.5, population_size = 40);
            attributes = clinical_presentation(incubation_period = 0.0, prob_asymptomatic = 0.5),
            progression = recover(6.0),
            interventions = [
                ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.4), FlagOnly(); depth = 2), Immune(),
            ]
        )
        members = 0
        for (pause, stop, infections) in ((1.5, 2.5, 4), (1.0, 3.0, 8)), seed in 1:200
            state = simulate(model; n_initial = 3, max_time = pause, rng = StableRNG(hash(seed)))
            state.continuation === nothing && continue
            trace(ind) = get(ind.state, :trace_time, Inf)
            before = trace.(individuals(state))
            continue_with_infections!(
                exposed(model), state, Dict(:all => infections); max_time = stop, group = ind -> :all
            )
            people = individuals(state)
            # A step cannot trace anyone in the past.
            @test all(((ind, t),) -> trace(ind) == t || trace(ind) > pause, zip(people, before))
            contacts = state.continuation.rts[1][2].kept
            sources = [Int[] for _ in people]
            for (from, reached) in contacts, (id, _) in reached
                from == id || is_asymptomatic(people[from]) || push!(sources[id], from)
            end
            for (from, reached) in contacts, (id, _) in reached
                (from != id && is_asymptomatic(people[from])) || continue
                # A member traced from someone other than this contact.
                any(!=(id), sources[from]) || continue
                members += 1
                @test is_traced(people[id])
            end
        end
        @test members > 0
    end

    @testset "a ring is offered each contact once, in a step and after it" begin
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 1.0, population_size = 40);
            attributes = clinical_presentation(incubation_period = 0.0, prob_asymptomatic = 0.5),
            progression = recover(6.0),
            interventions = [
                ContactTracing(OnSymptomOnset(), 0.5, Dirac(0.4), FlagOnly(); depth = 2), Immune(),
            ]
        )
        once(state) = all(values(EpiBranch._trace_log(state).records)) do attempts
            allunique((r.from, r.ring) for r in attempts)
        end
        for seed in 1:100
            state = simulate(model; n_initial = 3, max_time = 1.0, rng = StableRNG(hash(seed)))
            state.continuation === nothing && continue
            continue_with_infections!(
                exposed(model), state, Dict(:all => 4); max_time = 1.5, group = ind -> :all
            )
            @test once(state)
            state.continuation === nothing && continue
            state = simulate(model, state; max_time = 2.5)
            @test once(state)
        end
    end

    @testset "a ring offers the same contacts when the model is built again" begin
        # An array in the delay makes the rebuilt tracer a different object.
        build(depth) = ModelSpec(
            HomogeneousProcess(transmission_rate = 1.5, population_size = 40);
            attributes = clinical_presentation(incubation_period = 0.0, prob_asymptomatic = 0.5),
            progression = recover(6.0),
            interventions = [
                ContactTracing(
                    OnSymptomOnset(), 0.6, DiscreteNonParametric([0.1, 0.3], [0.5, 0.5]),
                    FlagOnly(); depth
                ), Immune(),
            ]
        )
        trace(ind) = get(ind.state, :trace_time, Inf)
        for depth in (2, 3), seed in 1:200
            model = build(depth)
            state = simulate(model; n_initial = 3, max_time = 1.5, rng = StableRNG(hash(seed)))
            state.continuation === nothing && continue
            again = copy(state)
            for (m, s) in ((model, state), (build(depth), again))
                continue_with_infections!(
                    exposed(m), s, Dict(:all => 0); max_time = 1.6, group = ind -> :all
                )
            end
            @test trace.(individuals(state)) == trace.(individuals(again))
        end
    end

    @testset "a contact offered to a ring again is not traced in the past" begin
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 3.0, population_size = 40);
            attributes = clinical_presentation(incubation_period = 0.0, prob_asymptomatic = 0.5),
            progression = recover(6.0),
            interventions = [
                ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.1), FlagOnly(); depth = 2), Immune(),
            ]
        )
        trace(ind) = get(ind.state, :trace_time, Inf)
        for seed in 1:100
            state = simulate(model; n_initial = 3, max_time = 1.5, rng = StableRNG(hash(seed)))
            state.continuation === nothing && continue
            before = trace.(individuals(state))
            continue_with_infections!(
                exposed(model), state, Dict(:all => 0); max_time = 1.51, group = ind -> :all
            )
            @test all(zip(individuals(state), before)) do (ind, t)
                trace(ind) == t || trace(ind) > 1.5
            end
        end
    end

    @testset "a trace follows its source when that is traced again" begin
        # Contacts traced from a case whose own trace is withdrawn or moved.
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.7, population_size = 60);
            attributes = clinical_presentation(incubation_period = 0.0, prob_asymptomatic = 0.5),
            progression = recover(6.0),
            interventions = [
                ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.5), Quarantine(duration = Inf); depth = 2),
            ]
        )
        trace(ind) = get(ind.state, :trace_time, Inf)
        for seed in 1:150
            state = simulate(model; n_initial = 4, max_time = 1.0, rng = StableRNG(seed))
            state.continuation === nothing && continue
            for stop in (1.1, 1.4, 1.8)
                state.continuation === nothing && break
                continue_with_infections!(
                    model, state, Dict(:all => 1); max_time = stop, group = ind -> :all
                )
            end
            people = individuals(state)
            possible = [Float64[] for _ in people]
            # A ring grows once from each member, from any time they can have been traced.
            for _ in 1:6, (from, contacts) in state.continuation.rts[1][2].kept, (id, t) in contacts
                source = people[from]
                # An asymptomatic case has its contacts traced only as a member of a ring.
                starts = is_asymptomatic(source) ? copy(possible[from]) :
                    [onset_time(source); possible[from]]
                for start in starts
                    from == id || push!(possible[id], max(start, t) + 0.5)
                end
                unique!(possible[id])
            end
            @test all(ind -> is_traced(ind) == isfinite(trace(ind)), people)
            @test all(people) do ind
                !(1.0 < trace(ind) < Inf) || any(t -> t ≈ trace(ind), possible[ind.id])
            end
        end
    end

    @testset "a run after a step repeats no contact between people infected before it" begin
        contacts(state, ids) = sort!(
            [
                (from, id, t) for (from, cs) in state.continuation.rts[1][2].kept
                    for (id, t) in cs if from in ids && id in ids && from != id
            ]
        )
        for progression in (recover(6.0), recover(Inf)), stops in ((1.8,), (1.4, 1.8))
            model = ModelSpec(
                HomogeneousProcess(transmission_rate = 0.9, population_size = 40);
                attributes = clinical_presentation(incubation_period = 0.0), progression,
                interventions = [ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.4), FlagOnly())]
            )
            drawn = during = later = placed = 0
            for seed in 1:200
                state = simulate(model; n_initial = 4, max_time = 1.0, rng = StableRNG(hash(seed)))
                state.continuation === nothing && continue
                ids = Set(i.id for i in individuals(state) if is_infected(i))
                before = contacts(state, ids)
                for stop in stops
                    continue_with_infections!(
                        model, state, Dict(:all => 2); max_time = stop, group = ind -> :all
                    )
                end
                after = contacts(state, ids)
                if progression[1].delay == 6.0
                    @test after == before
                else
                    # Windows without an end were only drawn up to the pause, so the step
                    # draws the rest of its own time, for pairs that had not met.
                    @test filter(c -> c[3] <= 1.0, after) == before
                    @test all(c -> c[3] <= stops[end], after)
                    @test allunique(c[1:2] for c in after)
                    during += length(after) - length(before)
                end
                simulate(model, state; max_time = 2.4)
                state.continuation === nothing && continue
                if progression[1].delay == 6.0
                    # Every window was drawn to its end before the pause.
                    @test contacts(state, ids) == before
                    drawn += length(before)
                else
                    later += count(c -> c[3] > 1.8, contacts(state, ids))
                end
                # Contacts with people the step infected were discarded, and are drawn again.
                early = Set(i.id for i in individuals(state) if i.infection_time <= 1.4)
                placed += count(contacts(state, early)) do (from, id, t)
                    from in ids && !(id in ids) && t > 1.8
                end
                infected = Set(i.id for i in individuals(state) if is_infected(i))
                everyone = [c[1:2] for c in contacts(state, infected)]
                progression[1].delay == 6.0 && @test allunique(everyone)
            end
            @test placed > 0
            @test progression[1].delay == 6.0 ? drawn > 0 : during > 0 && later > 0
        end
    end

    @testset "given infections leave only traces of contacts that happened" begin
        # Everyone is traced 0.4 days after each contact, whoever the contact infected.
        for action in (RecordOnly(), FlagOnly(), Quarantine(duration = Inf))
            model = ModelSpec(
                HomogeneousProcess(transmission_rate = 0.9, population_size = 40);
                attributes = clinical_presentation(incubation_period = 0.0),
                progression = recover(6.0), interventions = [
                    ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.4), action), Immune(),
                ]
            )
            function due(state)
                times = fill(Inf, length(individuals(state)))
                for (from, contacts) in state.continuation.rts[1][2].kept, (id, t) in contacts
                    from == id || (times[id] = min(times[id], t + 0.4))
                end
                return times
            end
            trace(ind) = get(ind.state, :trace_time, Inf)
            given_after_contact = 0
            for seed in 1:200
                state = simulate(model; n_initial = 3, max_time = 1.0, rng = StableRNG(hash(seed)))
                state.continuation === nothing && continue
                people = individuals(state)
                free = [i.id for i in people if !is_infected(i) && !is_immune(i)]
                sources = [i.id for i in people if is_infected(i) && isolation_time(i) > 1.6]
                (length(free) >= 3 && !isempty(sources)) || continue
                drawn = state.continuation.rts[1][2].kept
                given = [
                    (id = free[k], time = 1.2 + 0.1k, infector = sources[mod1(k, end)])
                        for k in 1:3
                ]
                given_after_contact += count(given) do g
                    any(((id, t),) -> id == g.id && 1.0 < t < g.time, drawn[g.infector])
                end
                continue_with_infections!(exposed(model), state, given; max_time = 1.8)
                people = individuals(state)
                @test all(g -> people[g.id].infection_time ≈ g.time, given)
                @test all(g -> people[g.id].parent_id == g.infector, given)
                @test trace.(people) ≈ due(state)
                simulate(model, state; max_time = 2.4)
                state.continuation === nothing ||
                    @test trace.(individuals(state)) ≈ due(state)
            end
            @test given_after_contact > 0
        end
    end

    @testset "a step moves nobody within a capacity that is full" begin
        tracing = ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.4), Quarantine(duration = Inf))
        for capacity in (3, 8)
            held = HeldCapacity(tracing; capacity, hold = 2.0)
            model = ModelSpec(
                HomogeneousProcess(transmission_rate = 1.5, population_size = 40);
                attributes = clinical_presentation(incubation_period = 0.0),
                progression = recover(6.0), interventions = [held, Immune()]
            )
            stays(state) = EpiBranch._held_stays(state, EpiBranch.capacity_key(tracing))
            stood = refused = lost = 0
            for seed in 1:200
                state = simulate(model; n_initial = 3, max_time = 1.5, rng = StableRNG(hash(seed)))
                state.continuation === nothing && continue
                before = Dict(
                    i.id => (is_quarantined(i), get(stays(state), i.id, nothing), isolation_time(i))
                        for i in individuals(state)
                )
                counted = [
                    (id, r.trace_time) for (id, records) in EpiBranch._trace_log(state).records
                        for r in records if r.hit && r.counted && r.not_before <= 1.5 &&
                        !is_infected(individuals(state)[id])
                ]
                # The times at which each person can be traced by contacts that happened.
                due = Dict{Int, Vector{Float64}}()
                for (from, contacts) in state.continuation.rts[1][2].kept, (id, t) in contacts
                    from != id && t <= 1.5 && push!(get!(() -> Float64[], due, id), t + 0.4)
                end
                continue_with_infections!(
                    exposed(model), state, Dict(:all => 0); max_time = 1.6, group = ind -> :all
                )
                for ind in individuals(state)
                    was, stay, time = before[ind.id]
                    is_quarantined(ind) && @test was
                    was && any(≈(stay[2]), get(due, ind.id, ())) || continue
                    # The trace that took up the place comes from a contact that happened.
                    stood += 1
                    @test get(stays(state), ind.id, nothing) == stay
                    @test is_quarantined(ind) && isolation_time(ind) == time
                end
                refused += count(id -> !before[id][1], keys(due))
                # A trace passed over for a person already counted takes the place up again,
                # unless the capacity is full by then.
                for (id, t) in counted
                    is_quarantined(individuals(state)[id]) && continue
                    lost += 1
                    @test any(u -> held_usage(held, state, u).held == capacity, t:0.05:(t + 2.0))
                end
                @test all(t -> held_usage(held, state, t).held <= capacity, 0.0:0.1:5.0)
            end
            @test stood > 0 && refused > 0 && lost > 0
        end
    end

    @testset "a step keeps quarantines held under a capacity" begin
        tracing = ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.4), Quarantine(duration = Inf))
        for capacity in (1000, 5)
            held = HeldCapacity(tracing; capacity, hold = 2.0)
            model = ModelSpec(
                HomogeneousProcess(transmission_rate = 0.5, population_size = 40);
                attributes = clinical_presentation(incubation_period = 0.0),
                progression = recover(6.0), interventions = [held]
            )
            checked = 0
            for seed in 1:100
                state = simulate(model; n_initial = 3, max_time = 1.5, rng = StableRNG(hash(seed)))
                state.continuation === nothing && continue
                happened = Set(
                    id for (from, contacts) in state.continuation.rts[1][2].kept
                        for (id, t) in contacts
                        if from != id && t <= 1.5 && is_quarantined(individuals(state)[id])
                )
                continue_with_infections!(
                    model, state, Dict(:all => 2); max_time = 2.0, group = ind -> :all
                )
                checked += length(happened)
                @test all(id -> is_quarantined(individuals(state)[id]), happened)
                capacity == 1000 && @test all(individuals(state)) do ind
                    is_traced(ind) == is_quarantined(ind)
                end
                @test all(t -> held_usage(held, state, t).held <= capacity, 0.0:0.1:3.0)
            end
            @test checked > 0
        end
    end

    @testset "a step leaves what other interventions set" begin
        effect(ind) = (isolation_time(ind), EpiBranch.traced_isolation_time(ind))
        tracing(action) = ContactTracing(OnSymptomOnset(), 0.5, Dirac(1.0), action)
        quarantine = Quarantine(duration = Inf)
        for (outside, own) in (
                (quarantine, FlagOnly()), (quarantine, quarantine),
                (FlagOnly(), FlagOnly()), (RecordOnly(), FlagOnly()),
            )
            model = ModelSpec(
                HomogeneousProcess(transmission_rate = 1.0, population_size = 40);
                attributes = clinical_presentation(incubation_period = 0.0),
                progression = recover(6.0), interventions = [
                    OutsideTracer(outside), tracing(own), Immune(),
                ]
            )
            checked = 0
            for seed in 1:600
                state = simulate(model; n_initial = 3, max_time = 1.5, rng = StableRNG(hash(seed)))
                state.continuation === nothing && continue
                quarantined = Set(i.id for i in individuals(state) if is_quarantined(i))
                # The outside tracer reaches these 0.4 days after the contact.
                happened = Dict{Int, Float64}()
                for (from, contacts) in state.continuation.rts[1][2].kept, (id, t) in contacts
                    (from != id && isodd(id) && t <= 1.5) || continue
                    happened[id] = min(get(happened, id, Inf), t + 0.4)
                end
                continue_with_infections!(
                    exposed(model), state, Dict(:all => 0); max_time = 1.6, group = ind -> :all
                )
                checked += length(happened)
                @test all(happened) do (id, due)
                    ind = individuals(state)[id]
                    is_traced(ind) && is_quarantined(ind) >= (id in quarantined) && (
                        outside isa RecordOnly || minimum(effect(ind)) <= due + 1.0e-9
                    )
                end
            end
            @test checked > 0
        end
    end

    @testset "a step leaves the trace time another tracer wrote" begin
        for apply in (true, false), first in (true, false)
            tracers = [
                OwnTimeTracer(apply, Inf),
                ContactTracing(OnSymptomOnset(), 0.6, Dirac(0.4), FlagOnly()),
            ]
            model = ModelSpec(
                HomogeneousProcess(transmission_rate = 0.9, population_size = 40);
                attributes = clinical_presentation(incubation_period = 0.0),
                progression = recover(6.0),
                interventions = [(first ? tracers : reverse(tracers))..., Immune()]
            )
            checked = 0
            for seed in 1:200
                state = simulate(model; n_initial = 3, max_time = 1.5, rng = StableRNG(hash(seed)))
                state.continuation === nothing && continue
                happened = Dict{Int, Float64}()
                for (from, contacts) in state.continuation.rts[1][2].kept, (id, t) in contacts
                    (from != id && isodd(id) && t <= 1.5) || continue
                    happened[id] = min(get(happened, id, Inf), t + 0.1)
                end
                # The second step withdraws nothing, and must not lose the time either.
                for max_time in (1.6, 1.7)
                    continue_with_infections!(
                        exposed(model), state, Dict(:all => 0); max_time, group = ind -> :all
                    )
                    for (id, due) in happened
                        ind = individuals(state)[id]
                        is_infected(ind) && continue
                        checked += 1
                        @test is_traced(ind)
                        @test get(ind.state, :trace_time, Inf) <= due + 1.0e-9
                    end
                end
            end
            @test checked > 0
        end
    end

    @testset "a step brings back no outside trace a schedule withdrew" begin
        # Traces of contacts before the pause arrive before the schedule starts, and it
        # withdraws them with every other trace of the person. Those after it are within.
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.9, population_size = 40);
            attributes = clinical_presentation(incubation_period = 0.0),
            progression = recover(6.0), interventions = [
                OwnTimeTracer(true, 1.0),
                Scheduled(
                    ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.4), RecordOnly());
                    start_time = 1.9
                ), Immune(),
            ]
        )
        withdrawn = 0
        for seed in 1:300
            state = simulate(model; n_initial = 3, max_time = 1.5, rng = StableRNG(hash(seed)))
            state.continuation === nothing && continue
            met = Set(
                id for (from, contacts) in state.continuation.rts[1][2].kept
                    for (id, t) in contacts if from != id && isodd(id) && t <= 0.9
            )
            withdrawn += count(id -> is_traced(individuals(state)[id]), met)
            continue_with_infections!(
                exposed(model), state, Dict(:all => 0); max_time = 1.6, group = ind -> :all
            )
            @test !any(met) do id
                ind = individuals(state)[id]
                !is_infected(ind) && is_traced(ind)
            end
        end
        @test withdrawn > 0
    end

    @testset "a step leaves traces by an action written outside the package" begin
        # `OnceOnly` keeps a key of its own, which a step does not know of.
        for wrap in (identity, ct -> HeldCapacity(ct; capacity = 5))
            model = ModelSpec(
                HomogeneousProcess(transmission_rate = 1.0, population_size = 40);
                attributes = clinical_presentation(incubation_period = 0.0),
                progression = recover(6.0), interventions = [
                    wrap(ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.4), OnceOnly())), Immune(),
                ]
            )
            effects(state) = [
                (is_traced(i), get(i.state, :trace_time, Inf), isolation_time(i), haskey(i.state, :once))
                    for i in individuals(state)
            ]
            traced = 0
            for seed in 1:100
                state = simulate(model; n_initial = 3, max_time = 1.5, rng = StableRNG(hash(seed)))
                state.continuation === nothing && continue
                before = effects(state)
                traced += count(first, before)
                continue_with_infections!(
                    exposed(model), state, Dict(:all => 0); max_time = 1.6, group = ind -> :all
                )
                @test effects(state) == before
            end
            @test traced > 0
        end
    end

    @testset "a ring offers nothing new to a person with a trace that has to stay" begin
        # The schedule would withdraw the trace that stands with the one it refuses.
        tracing = ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.1), CountRuns(); depth = 2)
        effects(ind) = (is_traced(ind), get(ind.state, :trace_time, Inf), get(ind.state, :runs, 0))
        traced = 0
        for cases in (6, 10, 14), seed in 1:300
            model = ModelSpec(
                HomogeneousProcess(transmission_rate = 1.5, population_size = 40);
                attributes = clinical_presentation(incubation_period = 0.0, prob_asymptomatic = 0.5),
                progression = recover(6.0),
                interventions = [Scheduled(tracing, s -> s.cumulative_cases < cases), Immune()]
            )
            state = simulate(model; n_initial = 3, max_time = 1.5, rng = StableRNG(hash(seed)))
            state.continuation === nothing && continue
            before = effects.(individuals(state))
            continue_with_infections!(
                exposed(model), state, Dict(:all => 0); max_time = 1.6, group = ind -> :all
            )
            for (ind, was) in zip(individuals(state), before)
                first(was) || continue
                traced += 1
                @test effects(ind) == was
            end
        end
        @test traced > 0
    end

    @testset "a step asks no wrapper about a contact twice" begin
        spec(interventions...) = ModelSpec(
            HomogeneousProcess(transmission_rate = 1.0, population_size = 40);
            attributes = clinical_presentation(incubation_period = 0.0),
            progression = recover(6.0), interventions = [interventions..., Immune()]
        )
        trace(ind) = get(ind.state, :trace_time, Inf)
        for wrap in (iv -> FirstContacts(iv, 4), iv -> EarlyTracing(iv, 8)),
                action in (Quarantine(duration = Inf), FlagOnly())
            model = spec(wrap(ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.4), action)))
            stood = 0
            for seed in 1:200
                state = simulate(model; n_initial = 3, max_time = 1.5, rng = StableRNG(hash(seed)))
                state.continuation === nothing && continue
                before = [copy(get(i.state, :tracers, Int[])) for i in individuals(state)]
                continue_with_infections!(
                    exposed(model), state, Dict(:all => 0); max_time = 1.6, group = ind -> :all
                )
                kept = state.continuation.rts[1][2].kept
                people = individuals(state)
                for ind in people
                    is_infected(ind) && continue
                    # Every tracer whose contact stands is still on record, and no other.
                    met(from) = [t for (id, t) in get(kept, from, ()) if id == ind.id]
                    due = [f => only(met(f)) for f in before[ind.id] if !isempty(met(f))]
                    @test sort(get(ind.state, :tracers, Int[])) == sort(first.(due))
                    # Onset is at infection, and each case traces from its onset.
                    at = [max(people[f].infection_time, t) + 0.4 for (f, t) in due]
                    @test trace(ind) ≈ minimum(at; init = Inf)
                    @test is_quarantined(ind) == (action isa Quarantine && !isempty(due))
                    stood += !isempty(due)
                end
            end
            @test stood > 0
        end
    end

    @testset "a step offers no contact a tracer was not eligible for" begin
        quarantine = Quarantine(duration = Inf)
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 1.0, population_size = 40);
            attributes = clinical_presentation(incubation_period = 0.0),
            progression = recover(6.0),
            interventions = [
                ContactTracing(OnSymptomOnset(), 0.5, Dirac(0.4), quarantine),
                ContactTracing(OnIsolation(), 1.0, Dirac(0.1), quarantine), Immune(),
            ]
        )
        tracers(state) = [copy(get(i.state, :tracers, Int[])) for i in individuals(state)]
        unmet = 0
        for seed in 1:500
            state = simulate(model; n_initial = 3, max_time = 1.0, rng = StableRNG(hash(seed)))
            state.continuation === nothing && continue
            before = tracers(state)
            continue_with_infections!(
                exposed(model), state, Dict(:all => 0); max_time = 1.3, group = ind -> :all
            )
            # A case has further contacts after its own quarantine, and they are traced.
            people, met_later = individuals(state), Set{Int}()
            for (id, contacts) in state.continuation.rts[1][2].kept, (other, time) in contacts
                time > 1.0 && isolation_time(people[id]) < time && push!(met_later, other)
            end
            newly = findall(.!issubset.(tracers(state), before))
            @test issubset(newly, met_later)
            unmet += length(people) - length(met_later)
        end
        @test unmet > 0
    end

    @testset "the traces of two tracers stand together after a step" begin
        # Whether a pair is traced, and after how long, is fixed by who they are.
        found(k) = FixedPairs(k)
        spec(actions...) = ModelSpec(
            HomogeneousProcess(transmission_rate = 1.2, population_size = 40);
            attributes = clinical_presentation(incubation_period = 0.0),
            progression = recover(6.0),
            interventions = [
                ContactTracing(OnSymptomOnset(), found(2), Dirac(0.7), actions[1]),
                ContactTracing(OnSymptomOnset(), found(3), Dirac(0.3), actions[2]), Immune(),
            ]
        )
        quarantine = Quarantine(duration = Inf)
        for actions in ((quarantine, quarantine), (quarantine, FlagOnly()))
            model = spec(actions...)
            both = 0
            for seed in 1:300
                state = simulate(model; n_initial = 3, max_time = 1.5, rng = StableRNG(hash(seed)))
                state.continuation === nothing && continue
                continue_with_infections!(
                    exposed(model), state, Dict(:all => 0); max_time = 1.6, group = ind -> :all
                )
                people = individuals(state)
                due = [[Float64[], Float64[]] for _ in people]
                for (from, contacts) in state.continuation.rts[1][2].kept, (id, t) in contacts
                    from == id && continue
                    start = max(people[from].infection_time, t)
                    (from + id) % 2 == 0 && push!(due[id][1], start + 0.7)
                    (from + id) % 3 == 0 && push!(due[id][2], start + 0.3)
                end
                for ind in people
                    is_infected(ind) && continue
                    first_by = minimum.(due[ind.id]; init = Inf)
                    both += all(isfinite, first_by)
                    @test get(ind.state, :trace_time, Inf) ≈ minimum(first_by)
                    removed = minimum(first_by[[a isa Quarantine for a in actions]]; init = Inf)
                    @test isolation_time(ind) ≈ removed
                end
            end
            @test both > 0
        end
    end

    @testset "a ring offers a contact again only from a member it passed over" begin
        offers = Tuple{Bool, Int, Int, Int}[]
        for depth in (2, 3)
            tracing = ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.1), FlagOnly(); depth)
            model = ModelSpec(
                HomogeneousProcess(transmission_rate = 1.5, population_size = 40);
                attributes = clinical_presentation(incubation_period = 0.0, prob_asymptomatic = 0.5),
                progression = recover(6.0), interventions = [NotesOffers(tracing, offers), Immune()]
            )
            again = 0
            for seed in 1:300
                empty!(offers)
                state = simulate(model; n_initial = 3, max_time = 1.5, rng = StableRNG(hash(seed)))
                state.continuation === nothing && continue
                before = copy(offers)
                empty!(offers)
                continue_with_infections!(
                    exposed(model), state, Dict(:all => 0); max_time = 1.6, group = ind -> :all
                )
                kept = state.continuation.rts[1][2].kept
                has(from, id) = any(c -> c[1] == id, get(kept, from, ()))
                for (hop, root, from, id) in offers
                    again += 1
                    @test hop && root != from && has(from, id)
                    # Whoever offered the contact in the same ring no longer has it.
                    earlier = [f for (_, r, f, i) in before if r == root && i == id]
                    @test !isempty(earlier) && !any(f -> has(f, id), earlier)
                end
            end
            @test again > 0
        end
    end

    @testset "a schedule that refuses a new offer leaves the traces that stand" begin
        tracing = ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.1), FlagOnly(); depth = 2)
        stood = 0
        for cases in (6, 10, 14), seed in 1:300
            model = ModelSpec(
                HomogeneousProcess(transmission_rate = 1.5, population_size = 40);
                attributes = clinical_presentation(incubation_period = 0.0, prob_asymptomatic = 0.5),
                progression = recover(6.0),
                interventions = [Scheduled(tracing, s -> s.cumulative_cases < cases), Immune()]
            )
            state = simulate(model; n_initial = 3, max_time = 1.5, rng = StableRNG(hash(seed)))
            state.continuation === nothing && continue
            standing = Dict(
                id => minimum(r.trace_time for r in records if r.hit && r.not_before <= 1.5)
                    for (id, records) in EpiBranch._trace_log(state).records
                    if any(r -> r.hit && r.in_schedule && r.not_before <= 1.5, records)
            )
            continue_with_infections!(
                exposed(model), state, Dict(:all => 0); max_time = 1.6, group = ind -> :all
            )
            for (id, time) in standing
                ind = individuals(state)[id]
                is_infected(ind) && continue
                stood += 1
                @test get(ind.state, :trace_time, Inf) <= time
            end
        end
        @test stood > 0
    end

    @testset "a second tracer does not hide the traces a schedule withdrew" begin
        first_tracer(delay, action) = ContactTracing(OnSymptomOnset(), 1.0, Dirac(delay), action)
        ring(delay, action) =
            ContactTracing(OnSymptomOnset(), 1.0, Dirac(delay), action; depth = 2)
        followed = FlagOnly(follow_up = 21.0)
        standing_traces(state) = Dict(
            id => [
                (r.from, r.trace_time, r.in_schedule) for r in records
                    if r.hit && r.not_before <= 1.5
            ]
                for (id, records) in EpiBranch._trace_log(state).records
                if any(r -> r.hit && r.in_schedule && r.not_before <= 1.5, records)
        )
        for (scheduled, unscheduled) in (
                (first_tracer(0.1, FlagOnly()), ring(0.3, followed)),
                # The new trace can arrive before those that stand.
                (first_tracer(2.0, FlagOnly()), ring(0.01, followed)),
            )
            stood = 0
            for cases in (6, 10, 14), seed in 1:300
                model = ModelSpec(
                    HomogeneousProcess(transmission_rate = 1.5, population_size = 40);
                    attributes = clinical_presentation(
                        incubation_period = 0.0, prob_asymptomatic = 0.5
                    ),
                    progression = recover(6.0),
                    interventions = [
                        Scheduled(scheduled, s -> s.cumulative_cases < cases), unscheduled,
                        Immune(),
                    ]
                )
                state = simulate(
                    model; n_initial = 3, max_time = 1.5, rng = StableRNG(hash(seed))
                )
                state.continuation === nothing && continue
                standing = standing_traces(state)
                continue_with_infections!(
                    exposed(model), state, Dict(:all => 0); max_time = 1.6, group = ind -> :all
                )
                after = standing_traces(state)
                for (id, traces) in standing
                    ind = individuals(state)[id]
                    is_infected(ind) && continue
                    stood += 1
                    @test issubset(traces, get(after, id, []))
                    @test get(ind.state, :trace_time, Inf) <= minimum(t[2] for t in traces)
                end
                # No flag is on record as set by tracing once it is gone.
                @test all(EpiBranch._trace_log(state).flags) do (id, position)
                    position <= EpiBranch._number_of_flags(individuals(state)[id])
                end
            end
            @test stood > 0
        end
    end

    @testset "a trace made again keeps what a function drew for it" begin
        drawn = Tuple{Int, Float64}[]
        delay = (rng, ind) -> (d = randexp(rng); push!(drawn, (ind.id, d)); d)
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 1.0, population_size = 40);
            attributes = clinical_presentation(incubation_period = 0.0),
            progression = recover(6.0),
            interventions = [
                Isolation(delay = 5.0, duration = Inf),
                ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.4), FlagOnly(; delay)), Immune(),
            ]
        )
        # The default generator belongs to the task, so its state has to be copied another way.
        seeded(seed) = StableRNG(hash(seed))
        default(seed) = Random.seed!(seed)
        for generator in (seeded, default)
            again = 0
            for seed in 1:100
                empty!(drawn)
                state = simulate(model; n_initial = 3, max_time = 1.5, rng = generator(seed))
                state.continuation === nothing && continue
                before = copy(drawn)
                empty!(drawn)
                continue_with_infections!(
                    exposed(model), state, Dict(:all => 0); max_time = 1.6, group = ind -> :all
                )
                again += length(drawn)
                @test issubset(drawn, before)
            end
            @test again > 0
        end
    end

    @testset "keeping a record of the traces changes no draw" begin
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.5, population_size = 80);
            attributes = clinical_presentation(incubation_period = 1.0, prob_asymptomatic = 0.5),
            progression = recover(5.0),
            interventions = [
                ContactTracing(
                    OnSymptomOnset(), 0.6, Exponential(0.5),
                    FlagOnly(probability = 0.5, delay = Exponential(1.0))
                ),
            ]
        )
        times(state) = [ind.infection_time for ind in individuals(state)]
        # Only a run with a finite `max_time` keeps the record.
        for seed in 1:20
            @test isequal(
                times(simulate(model; n_initial = 3, max_time = 1.0e6, rng = StableRNG(seed))),
                times(simulate(model; n_initial = 3, rng = StableRNG(seed)))
            )
        end
    end

    @testset "a paused run keeps no copy of the generator per trace" begin
        spec(action) = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.5, population_size = 500);
            attributes = clinical_presentation(incubation_period = 1.0),
            progression = recover(6.0),
            interventions = [ContactTracing(OnSymptomOnset(), 0.6, Dirac(0.4), action)]
        )
        for action in (
                FlagOnly(probability = 0.5, delay = Exponential(1.0)),
                Quarantine(duration = Gamma(2.0, 5.0)), OnceOnly(),
            )
            state = simulate(spec(action); n_initial = 5, max_time = 9.0, rng = MersenneTwister(1))
            records = reduce(vcat, values(EpiBranch._trace_log(state).records))
            @test any(r -> r.applied, records)
            @test all(r -> r.rng === nothing, records)
        end
    end

    @testset "a run that ends before `max_time` keeps no record of its traces" begin
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.5, population_size = 100);
            attributes = clinical_presentation(incubation_period = 1.0),
            progression = recover(6.0),
            interventions = [ContactTracing(OnSymptomOnset(), 0.6, Dirac(0.4), FlagOnly())]
        )
        state = simulate(model; n_initial = 5, max_time = 5.0, rng = StableRNG(1))
        @test state.continuation !== nothing
        @test EpiBranch._trace_log(state) !== nothing
        for ended in (
                simulate(model, state; max_time = 500.0),
                simulate(model; n_initial = 5, max_time = 500.0, rng = StableRNG(1)),
            )
            @test ended.continuation === nothing
            @test any(is_traced, individuals(ended))
            @test EpiBranch._trace_log(ended) === nothing
        end
    end

    @testset "a discarded contact widens no ring" begin
        # Asymptomatic cases start no ring, so the contacts on record give the hops each
        # person can have left, and the times they can have been traced.
        trace(ind) = get(ind.state, :trace_time, Inf)
        left(ind) = get(ind.state, :_ring_remaining, 0)
        function supported(state, depth)
            people = individuals(state)
            contacts = state.continuation.rts[1][2].kept
            hops = fill(-1, length(people))
            times = [Float64[] for _ in people]
            # A ring grows once from each member, from any time they can have been traced.
            for _ in 1:6, (from, reached) in contacts, (id, t) in reached
                from == id && continue
                source = people[from]
                for start in times[from]
                    push!(times[id], max(start, t) + 0.5)
                end
                unique!(times[id])
                is_asymptomatic(source) && continue
                hops[id] = depth - 1
                push!(times[id], max(source.infection_time, t) + 0.5)
            end
            for hop in (depth - 1):-1:1, from in findall(==(hop), hops)
                for (id, _) in get(contacts, from, ())
                    from == id || (hops[id] = max(hops[id], hop - 1))
                end
            end
            return hops, times
        end
        # A plain run between two steps draws new contacts from the traces the first left.
        plans = (
            [(1.5, true), (2.0, false), (2.5, true), (3.0, true)] => 1:100,
            [(1.5, true), (2.5, true), (3.0, false), (3.5, true)] => (181, 215),
        )
        for depth in (2, 3), (plan, seeds) in plans
            model = ModelSpec(
                HomogeneousProcess(transmission_rate = 0.6, population_size = 40);
                attributes = clinical_presentation(
                    incubation_period = 0.0, prob_asymptomatic = 0.6
                ),
                progression = recover(6.0),
                interventions = [ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.5), FlagOnly(); depth)]
            )
            narrowed = 0
            for seed in seeds
                state = simulate(model; n_initial = 4, max_time = 1.0, rng = StableRNG(hash(seed)))
                pause = 1.0
                for (stop, placed) in plan
                    state.continuation === nothing && break
                    before = map(left, individuals(state))
                    if placed
                        continue_with_infections!(
                            model, state, Dict(:all => 2); max_time = stop, group = ind -> :all
                        )
                    else
                        simulate(model, state; max_time = stop)
                    end
                    (state.continuation === nothing || !placed) && (pause = stop; continue)
                    people = individuals(state)
                    hops, times = supported(state, depth)
                    @test all(left.(people) .<= max.(hops, 0))
                    seeds isa UnitRange && @test all(people) do ind
                        !(pause < trace(ind) < Inf) || any(≈(trace(ind)), times[ind.id])
                    end
                    narrowed += count(ind -> is_traced(ind) && left(ind) < before[ind.id], people)
                    pause = stop
                end
            end
            seeds isa UnitRange && @test narrowed > 0
        end
    end

    @testset "a copy steps as its original does" begin
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 1.2, population_size = 40);
            attributes = clinical_presentation(incubation_period = 0.0, prob_asymptomatic = 0.4),
            progression = recover(6.0),
            interventions = [
                ContactTracing(OnSymptomOnset(), 0.7, Exponential(0.5), Quarantine(duration = Inf); depth = 2),
                Immune(),
            ]
        )
        result(state) = [
            (ind.infection_time, isolation_time(ind), get(ind.state, :trace_time, Inf))
                for ind in individuals(state)
        ]
        compared = 0
        for seed in 1:100
            state = simulate(model; n_initial = 4, max_time = 1.0, rng = StableRNG(hash(seed)))
            state.continuation === nothing && continue
            twin = copy(state)
            attempts() = [
                (id, r.from, r.hit, r.applied, r.opened)
                    for (id, records) in EpiBranch._trace_log(state).records for r in records
            ]
            before = attempts()
            step!(s) = continue_with_infections!(
                exposed(model), s, Dict(:all => 1); max_time = 1.4, group = ind -> :all
            )
            step!(twin)
            @test attempts() == before
            step!(state)
            compared += 1
            @test isequal(result(twin), result(state))
        end
        @test compared > 0
    end

    @testset "the level is the count over the summed hazard" begin
        # One person at risk over a step inside the infector's window: the
        # hazard is the rate times the step.
        model = ModelSpec(
            NetworkProcess([[2], [1]], Exponential(5.0)); progression = recover(100.0)
        )
        state = simulate(model; initial_cases = [1], max_time = 0.001, rng = StableRNG(2))
        levels = continue_with_infections!(
            model, state, Dict(:x => 1); max_time = 3.0, group = ind -> :x
        )
        # The person leaves the hazard when infected.
        infected_at = individuals(state)[2].infection_time
        @test 0.001 < infected_at <= 3.0
        @test levels.level[:x] ≈ 1 / ((infected_at - 0.001) / 5)
    end

    @testset "who is infected and when follow the hazards" begin
        # A hub with three leaves at rates 1, 2 and 3 per day: given one
        # infection in the step, leaf k is chosen in proportion to its rate.
        adjacency = [[2, 3, 4], [1], [1], [1]]
        kernel_for = [
            [Exponential(1.0), Exponential(0.5), Exponential(1 / 3)],
            [Exponential(1.0)], [Exponential(0.5)], [Exponential(1 / 3)],
        ]
        model = ModelSpec(
            NetworkProcess(adjacency, kernel_for); progression = recover(100.0)
        )
        rng = StableRNG(11)
        chosen = zeros(Int, 3)
        times = Float64[]
        for _ in 1:3000
            state = simulate(model; initial_cases = [1], max_time = 1.0e-6, rng = rng)
            continue_with_infections!(
                model, state, Dict(:x => 1); max_time = 1.0, group = ind -> :x
            )
            new = only(
                ind for ind in individuals(state)
                    if is_infected(ind) && ind.id != 1 && ind.infection_time > 1.0e-6
            )
            chosen[new.id - 1] += 1
            push!(times, new.infection_time)
        end
        @test chosen ./ sum(chosen) ≈ [1, 2, 3] ./ 6 atol = 0.03
        # Given one infection in a step with constant hazards, its time is uniform.
        @test mean(times) ≈ 0.5 atol = 0.02
    end

    @testset "the level averages one over counts drawn from the model" begin
        model = ModelSpec(
            NetworkProcess(band(60, 3), Exponential(10.0)); progression = recover(8.0)
        )
        rng = StableRNG(6)
        levels = Float64[]
        for _ in 1:300
            # Contacts drawn before the pause stand when a run is continued, so
            # each replicate starts from a new pause.
            base = simulate(model; n_initial = 4, max_time = 3.0, rng = rng)
            natural = simulate(model, copy(base); max_time = 4.0, rng = rng)
            counts = Dict(
                g => count(
                    ind -> is_infected(ind) && group_of(ind) == g &&
                        ind.infection_time > 3.0, individuals(natural)
                ) for g in (:a, :b)
            )
            lv = continue_with_infections!(
                model, copy(base), counts; max_time = 4.0, group = group_of
            )
            append!(levels, values(lv.level))
        end
        # A group with nothing at risk has no level; whether it has is set by the pause.
        @test mean(filter(!isnan, levels)) ≈ 1 atol = 0.1
    end

    @testset "isolation closes the window, other blocks are refused" begin
        adjacency = band(40, 2)
        isolating = ModelSpec(
            NetworkProcess(adjacency, Exponential(3.0));
            progression = recover(20.0),
            interventions = [Isolation(delay = Exponential(1.0), duration = Inf)]
        )
        state = simulate(isolating; n_initial = 2, max_time = 3.0, rng = StableRNG(4))
        levels = continue_with_infections!(
            isolating, state, Dict(:a => 1, :b => 0); max_time = 5.0, group = group_of
        )
        @test levels.level[:b] == 0.0
        @test levels.level[:a] > 0

        partial = ModelSpec(
            NetworkProcess(adjacency, Exponential(3.0));
            progression = recover(20.0), interventions = [PartialBlock()]
        )
        state = simulate(partial; n_initial = 2, max_time = 3.0, rng = StableRNG(4))
        @test_throws ArgumentError continue_with_infections!(
            partial, state, Dict(:a => 1); max_time = 5.0, group = group_of
        )
    end

    @testset "contact tracing and ring vaccination act during the step" begin
        adjacency = [[mod1(i + d, 200) for d in (-2, -1, 1, 2)] for i in 1:200]
        model = ModelSpec(
            NetworkProcess(
                adjacency, Exponential(5.0); from = :onset, until = (:recovered,)
            );
            progression = [
                Transition(:onset; from = :infection, delay = Gamma(2, 1)),
                Transition(:recovered; from = :onset, delay = 6.0, terminal = true),
            ],
            interventions = [
                ContactTracing(OnSymptomOnset(), 0.7, Dirac(3.0), FlagOnly(follow_up = 21.0)),
                RingVaccination(
                    leaky_efficacy = 0.0, all_or_nothing_efficacy = 1.0, coverage = 0.8,
                    delay_to_immunity = 10.0
                ),
            ]
        )
        for seed in 1:6
            state = simulate(model; n_initial = 3, max_time = 4.0, rng = StableRNG(seed))
            before = copy(linelist(state).id)
            doses = count(ind -> haskey(ind.state, :vaccination_time), individuals(state))
            levels = continue_with_infections!(
                model, state, Dict(1 => 3); max_time = 8.0, group = person -> 1
            )
            @test state.cumulative_cases == length(before) + 3
            @test levels.level[1] > 0
            @test count(ind -> haskey(ind.state, :vaccination_time), individuals(state)) >
                doses
        end
    end

    @testset "an action applied mid-step protects its person from later draws" begin
        adjacency = [[mod1(i + d, 200) for d in (-2, -1, 1, 2)] for i in 1:200]
        model = ModelSpec(
            NetworkProcess(
                adjacency, Exponential(5.0); from = :onset, until = (:recovered,)
            );
            progression = [
                Transition(:onset; from = :infection, delay = Gamma(2, 1)),
                Transition(:recovered; from = :onset, delay = 6.0, terminal = true),
            ],
            interventions = [
                ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.1), FlagOnly(follow_up = 21.0)),
                RingVaccination(
                    leaky_efficacy = 1.0, all_or_nothing_efficacy = 1.0, coverage = 0.5,
                    delay_to_immunity = 0.1
                ),
            ]
        )
        immune_before_end = 0
        for seed in 1:6
            state = simulate(model; n_initial = 3, max_time = 4.0, rng = StableRNG(seed))
            before = copy(linelist(state).id)
            continue_with_infections!(
                model, state, Dict(1 => 3); max_time = 8.0, group = person -> 1
            )
            for ind in individuals(state)
                is_infected(ind) && ind.id ∉ before || continue
                # Nobody is infected once their dose has taken effect.
                @test ind.infection_time < immunity_time(ind)
            end
            last_draw = maximum(
                ind.infection_time for ind in individuals(state)
                    if is_infected(ind) && ind.id ∉ before
            )
            immune_before_end += count(
                ind -> 4.0 < immunity_time(ind) < last_draw, individuals(state)
            )
        end
        # Doses took effect before the last draw, so the check above could have failed.
        @test immune_before_end > 0
    end

    @testset "other blocks are refused alongside actions" begin
        mixed = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.6, population_size = 200);
            progression = recover(6.0),
            interventions = [
                PartialBlock(),
                ContactTracing(OnSymptomOnset(), 0.7, Dirac(3.0), FlagOnly(follow_up = 21.0)),
            ]
        )
        state = simulate(mixed; n_initial = 3, max_time = 5.0, rng = StableRNG(1))
        @test_throws ArgumentError continue_with_infections!(
            mixed, state, Dict(:a => 1); max_time = 6.0, group = group_of
        )
    end

    @testset "refusals leave the state unchanged" begin
        model = ModelSpec(
            NetworkProcess(band(60, 3), Exponential(5.0)); progression = recover(8.0)
        )
        state = simulate(model; n_initial = 3, max_time = 4.0, rng = StableRNG(1))
        cases = state.cumulative_cases
        run(counts; kwargs...) = continue_with_infections!(
            model, state, counts; max_time = 6.0, group = group_of, kwargs...
        )
        @test_throws ArgumentError run(Dict(:a => -1))
        @test_throws ArgumentError run(Dict(:a => 25))
        @test_throws ArgumentError run(Dict(:c => 1))
        @test_throws ArgumentError continue_with_infections!(
            model, state, Dict(:a => 1); max_time = 4.0, group = group_of
        )
        @test state.cumulative_cases == cases
        @test state.continuation.max_time == 4.0
        done = simulate(model; n_initial = 1, rng = StableRNG(1))
        @test_throws ArgumentError continue_with_infections!(
            model, done, Dict(:a => 1); max_time = 6.0, group = group_of
        )
        branching = BranchingProcess(Poisson(2.0), Exponential(1.0))
        @test_throws ArgumentError continue_with_infections!(
            branching, simulate(branching; max_time = 2.0, rng = StableRNG(1)),
            Dict(:a => 1); max_time = 3.0, group = group_of
        )
    end

    @testset "a contact blocked before the window opens is left out" begin
        n = 200
        adjacency = [[mod1(i + d, n) for d in (-2, -1, 1, 2)] for i in 1:n]
        calendar = Steps([5.0], [1.0, 0.5])
        kernel = PairKernel(
            (_, s, t) -> (profile = Exponential(10.0), calendar = calendar);
            state = fill((;), n)
        )
        model = ModelSpec(
            NetworkProcess(adjacency, kernel; from = :onset, until = (:recovered,));
            progression = [
                Transition(:onset; from = :infection, delay = Uniform(0.5, 12.0)),
                Transition(:recovered; from = :onset, delay = 8.0, terminal = true),
            ],
            interventions = [
                MassVaccination(leaky_efficacy = 1.0, coverage = 0.5, eligibility_time = 2.0),
            ]
        )
        state = simulate(model; n_initial = 20, max_time = 1.0, rng = StableRNG(1))
        @test continue_with_infections!(
            model, state, Dict(1 => 1); max_time = 2.5, group = person -> 1
        ) isa Any
    end
end

@testset "continue_with_infections! on a network with given infections" begin
    n = 200
    adjacency = [
        [mod1(i - 1, n), mod1(i + 1, n), mod1(i + 7, n), mod1(i - 7, n)] for i in 1:n
    ]
    model = ModelSpec(
        NetworkProcess(adjacency, Exponential(5.0));
        progression = [Transition(:recovered; from = :infection, delay = 6.0, terminal = true)]
    )
    infected_at(s) = sort([(i.id, i.infection_time, i.parent_id) for i in individuals(s) if is_infected(i)])

    for seed in 1:3
        state = simulate(model; n_initial = 5, max_time = 4.0, rng = StableRNG(seed))
        reference = copy(state)
        simulate(model, reference; max_time = 5.0)
        given = [
            (id = i.id, time = i.infection_time, infector = i.parent_id)
                for i in individuals(reference) if 4.0 < i.infection_time <= 5.0
        ]
        copied = copy(state)
        (; level, hazard) = continue_with_infections!(model, copied, given; max_time = 5.0)
        @test infected_at(copied) == infected_at(reference)
        @test copied.continuation.max_time == 5.0
        @test only(keys(level)) == :all
        @test only(values(level)) > 0
        @test only(values(level)) == length(given) / hazard[:all]

        grouped = continue_with_infections!(
            model, copy(state), given; max_time = 5.0, group = i -> i.id <= 100 ? :low : :high
        )
        @test issubset(Set(i.id <= 100 ? :low : :high for i in given), keys(grouped.level))
        @test keys(grouped.level) == keys(grouped.hazard)
        # Given infections in reverse order give the same state.
        shuffled = copy(state)
        continue_with_infections!(model, shuffled, reverse(given); max_time = 5.0)
        @test infected_at(shuffled) == infected_at(reference)
        @test simulate(model, copied; max_time = 7.0).cumulative_cases >=
            reference.cumulative_cases
    end

    @testset "impossible infections throw and leave the state unchanged" begin
        state = simulate(model; n_initial = 5, max_time = 4.0, rng = StableRNG(1))
        reference = copy(state)
        simulate(model, reference; max_time = 5.0)
        given = [
            (id = i.id, time = i.infection_time, infector = i.parent_id)
                for i in individuals(reference) if 4.0 < i.infection_time <= 5.0
        ]
        before = infected_at(state)
        first_ = given[1]
        stranger = findfirst(i -> !is_infected(i) && i.id != first_.id, individuals(reference))
        # The infector is not infected.
        @test_throws ArgumentError continue_with_infections!(
            model, state, [(id = first_.id, time = first_.time, infector = stranger)]; max_time = 5.0
        )
        # The infection falls inside the step. The infector has recovered by then.
        short = ModelSpec(
            NetworkProcess(adjacency, Exponential(5.0));
            progression = [Transition(:recovered; from = :infection, delay = 2.0, terminal = true)]
        )
        short_state = simulate(short; n_initial = 20, max_time = 4.0, rng = StableRNG(1))
        old = first(
            i for i in individuals(short_state)
                if is_infected(i) && i.infection_time < 3.0 &&
                any(j -> !is_infected(individuals(short_state)[j]), adjacency[i.id])
        )
        target = first(
            j for j in adjacency[old.id] if !is_infected(individuals(short_state)[j])
        )
        @test_throws "is not infectious at time" continue_with_infections!(
            short, short_state, [(id = target, time = 4.5, infector = old.id)]; max_time = 5.0
        )
        # The time is outside the step, or the person is already infected.
        @test_throws ArgumentError continue_with_infections!(
            model, state, [(id = first_.id, time = 3.0, infector = first_.infector)]; max_time = 5.0
        )
        @test_throws ArgumentError continue_with_infections!(
            model, state,
            [(id = first_.infector, time = 4.5, infector = first_.infector)]; max_time = 5.0
        )
        # The infector and the person are not neighbours.
        far = (first_.infector + 50 - 1) % n + 1
        @test_throws ArgumentError continue_with_infections!(
            model, state, [(id = far, time = first_.time, infector = first_.infector)]; max_time = 5.0
        )
        # An id or infector outside the population, or not an integer.
        for bad in (0, -1, n + 1, 10^6)
            @test_throws ArgumentError continue_with_infections!(
                model, state, [(id = bad, time = first_.time, infector = first_.infector)];
                max_time = 5.0
            )
            @test_throws ArgumentError continue_with_infections!(
                model, state, [(id = first_.id, time = first_.time, infector = bad)];
                max_time = 5.0
            )
        end
        @test_throws ArgumentError continue_with_infections!(
            model, state, [(id = 1.5, time = first_.time, infector = first_.infector)];
            max_time = 5.0
        )
        @test infected_at(state) == before
        @test state.continuation.max_time == 4.0
    end

    @testset "a protected person cannot be infected" begin
        vaccinated = ModelSpec(
            NetworkProcess(adjacency, Exponential(5.0); from = :onset, until = (:recovered,));
            progression = [
                Transition(:onset; from = :infection, delay = Gamma(2, 1)),
                Transition(:recovered; from = :onset, delay = 6.0, terminal = true),
            ],
            interventions = [
                ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.1), FlagOnly(follow_up = 21.0)),
                RingVaccination(
                    leaky_efficacy = 0.0, all_or_nothing_efficacy = 1.0, coverage = 1.0,
                    delay_to_immunity = 0.0
                ),
            ]
        )
        state = simulate(vaccinated; n_initial = 3, max_time = 8.0, rng = StableRNG(1))
        pair = nothing
        for ind in filter(i -> is_infected(i) && i.id >= 1, individuals(state)),
                nb in adjacency[ind.id]

            person = individuals(state)[nb]
            if is_infected(ind) && !is_infected(person) && haskey(person.state, :vaccination_time)
                pair = (ind.id, nb)
                break
            end
        end
        @test pair !== nothing
        before = infected_at(state)
        @test_throws ArgumentError continue_with_infections!(
            vaccinated, state, [(id = pair[2], time = 8.5, infector = pair[1])]; max_time = 9.0
        )
        @test infected_at(state) == before
    end
end

@testset "continue_with_infections! under mass action" begin
    recover(d) = [Transition(:recovered; from = :infection, delay = d, terminal = true)]
    group_of(ind) = ind.id <= 80 ? :a : :b
    model = ModelSpec(
        HomogeneousProcess(transmission_rate = 0.6, population_size = 200);
        progression = recover(6.0)
    )

    @testset "counts, times and infectors" begin
        carried = Int[]
        for seed in 1:5
            state = simulate(model; n_initial = 3, max_time = 5.0, rng = StableRNG(seed))
            before = copy(linelist(state).id)
            levels = continue_with_infections!(
                model, state, Dict(:a => 4, :b => 3); max_time = 6.0, group = group_of
            )
            new = filter(ind -> is_infected(ind) && ind.id ∉ before, individuals(state))
            @test count(ind -> group_of(ind) == :a, new) == 4
            @test count(ind -> group_of(ind) == :b, new) == 3
            @test all(ind -> 5.0 < ind.infection_time <= 6.0, new)
            @test all(
                ind -> individuals(state)[ind.parent_id].infection_time < ind.infection_time,
                new
            )
            @test all(>(0), values(levels.level))
            @test state.continuation.max_time == 6.0
            # Carrying on redraws the pending contacts from the original route.
            push!(carried, simulate(model, state; max_time = 12.0).cumulative_cases)
            @test carried[end] >= length(before) + 7
        end
        @test maximum(carried) > 40
    end

    @testset "tracing at probability 1 reaches every infection from its infector" begin
        traced = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.6, population_size = 200);
            progression = recover(6.0),
            interventions = [
                ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.1), FlagOnly(follow_up = 21.0)),
            ]
        )
        infected_ids(state) = Set(ind.id for ind in individuals(state) if is_infected(ind))
        function from_infector(state, ids)
            people = individuals(state)
            return all(id -> people[id].parent_id in people[id].state[:tracers], ids)
        end
        for seed in 1:4
            state = simulate(traced; n_initial = 3, max_time = 2.0, rng = StableRNG(seed))
            before = infected_ids(state)
            continue_with_infections!(
                traced, state, Dict(:all => 8); max_time = 4.0, group = ind -> :all
            )
            during = infected_ids(state)
            new = collect(setdiff(during, before))
            @test !isempty(new)
            @test from_infector(state, new)
            simulate(traced, state; max_time = 7.0)
            later = collect(setdiff(infected_ids(state), during))
            @test !isempty(later)
            @test from_infector(state, later)
        end
        # Infections given as `(id, time, infector)` are traced from their infectors,
        # whether the infector was infected before the pause or in the step.
        for seed in 1:4
            state = simulate(traced; n_initial = 3, max_time = 2.0, rng = StableRNG(seed))
            before = infected_ids(state)
            people = individuals(state)
            rng = StableRNG(seed)
            targets = collect(
                Iterators.take(
                    (ind.id for ind in people if !is_infected(ind)), 6
                )
            )
            old = rand(rng, collect(before), 3)
            given = [
                (id = targets[k], time = 2.0 + 0.1k, infector = old[k]) for k in 1:3
            ]
            # The first target also infects the fourth, from within the step.
            push!(given, (id = targets[4], time = 2.5, infector = targets[1]))
            continue_with_infections!(traced, state, given; max_time = 3.0)
            @test infected_ids(state) == union(before, targets[1:4])
            @test from_infector(state, targets[1:4])
            simulate(traced, state; max_time = 6.0)
            later = collect(setdiff(infected_ids(state), before, targets[1:4]))
            @test !isempty(later)
            @test from_infector(state, later)
        end
        # A step leaves the doses that contacts drawn after the pause led to, and the traces
        # by an action written outside the package.
        flagging = ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.1), FlagOnly())
        for interventions in (
                [flagging, RingVaccination(leaky_efficacy = 0.0)],
                [ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.1), OnceOnly())],
            )
            unsupported = ModelSpec(
                HomogeneousProcess(transmission_rate = 0.6, population_size = 200);
                attributes = clinical_presentation(incubation_period = 1.0),
                progression = recover(8.0), interventions
            )
            state = simulate(unsupported; n_initial = 3, max_time = 2.0, rng = StableRNG(1))
            before = infected_ids(state)
            target = findfirst(!is_infected, individuals(state))
            @test_throws "such as `RingVaccination`" continue_with_infections!(
                unsupported, state, [(id = target, time = 2.5, infector = first(before))];
                max_time = 3.0
            )
            @test infected_ids(state) == before
            @test state.continuation.max_time == 2.0
            # What they did stays when a model without them continues the run.
            supported = ModelSpec(
                HomogeneousProcess(transmission_rate = 0.6, population_size = 200);
                attributes = clinical_presentation(incubation_period = 1.0),
                progression = recover(8.0), interventions = [flagging]
            )
            for pause in (2.0, 2.2)
                pause > 2.0 && simulate(supported, state; max_time = pause)
                person = findfirst(!is_infected, individuals(state))
                @test_throws "earlier in the run" continue_with_infections!(
                    supported, state,
                    [(id = person, time = 2.5, infector = first(before))]; max_time = 3.0
                )
                @test !is_infected(individuals(state)[person])
            end
        end
        # A case quarantined in the step has no contacts after its quarantine starts.
        quarantined = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.6, population_size = 200);
            attributes = clinical_presentation(incubation_period = 0.0),
            interventions = [
                ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.1), Quarantine(duration = Inf)),
            ]
        )
        for seed in 1:4
            state = simulate(quarantined; n_initial = 3, max_time = 1.0, rng = StableRNG(seed))
            before = infected_ids(state)
            continue_with_infections!(
                quarantined, state, Dict(:all => 4); max_time = 2.0, group = ind -> :all
            )
            placed = setdiff(infected_ids(state), before)
            @test length(placed) == 4
            simulate(quarantined, state; max_time = 5.0)
            people = individuals(state)
            kept = state.continuation.rts[1][2].kept
            @test all(placed) do id
                all(c -> c[2] <= people[id].state[:trace_time], get(kept, id, ()))
            end
        end
        # A window that never closes is resumed without being redrawn.
        open_window = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.3, population_size = 200);
            interventions = [
                ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.1), FlagOnly(follow_up = 21.0)),
            ]
        )
        for seed in 1:4
            state = simulate(open_window; n_initial = 3, max_time = 2.0, rng = StableRNG(seed))
            before = infected_ids(state)
            simulate(open_window, state; max_time = 5.0)
            later = collect(setdiff(infected_ids(state), before))
            @test !isempty(later)
            @test from_infector(state, later)
        end
    end

    @testset "contacts among infected people are drawn and traced in a step" begin
        followed = ModelSpec(
            HomogeneousProcess(transmission_rate = 1.5, population_size = 40);
            attributes = clinical_presentation(incubation_period = 0.0),
            progression = recover(6.0),
            interventions = [ContactTracing(OnSymptomOnset(), 0.3, Dirac(0.1), RecordOnly())]
        )
        # In one step the contacts can only come from within it. In short steps most are
        # drawn at the start of a later one.
        for ends in ([2.0], 1.1:0.1:2.0)
            # Contacts after the pause with cases from before it and from after it, by cases from
            # before and after it, and the traces of the new cases: whole run, then in steps.
            contacts = zeros(Int, 2, 2, 2)
            traced = zeros(Int, 2)
            cases = 0
            for seed in 1:300
                whole = simulate(followed; n_initial = 4, max_time = 1.0, rng = StableRNG(hash(seed)))
                stepped = copy(whole)
                old = Set(ind.id for ind in individuals(whole) if is_infected(ind))
                simulate(followed, whole; max_time = 2.0)
                times = [ind.infection_time for ind in individuals(whole)]
                for (start, t) in zip([1.0; ends[1:(end - 1)]], ends)
                    n = count(x -> start < x <= t, times)
                    continue_with_infections!(
                        followed, stepped, Dict(:all => n); max_time = t, group = ind -> :all
                    )
                end
                cases += count(is_infected, individuals(whole)) - length(old)
                for (k, state) in enumerate((whole, stepped))
                    people = individuals(state)
                    for (from, met) in state.continuation.rts[1][2].kept, (id, t) in met
                        # A normal run also lists a case among its own contacts, with no effect.
                        from != id && 1.0 < t <= 2.0 || continue
                        people[id].infection_time < t - 1.0e-9 || continue
                        contacts[1 + (from in old), 1 + (id in old), k] += 1
                    end
                    traced[k] += count(people) do ind
                        is_infected(ind) && !(ind.id in old) && get(ind.state, :trace_time, Inf) <= 2.0
                    end
                end
            end
            for a in 1:2, b in 1:2
                @test isapprox(contacts[a, b, 2], contacts[a, b, 1]; rtol = 0.12)
            end
            @test abs(traced[2] - traced[1]) / cases < 0.03
        end
    end

    @testset "contacts after a draw that fails are traced once" begin
        shielded = ModelSpec(
            HomogeneousProcess(transmission_rate = 1.5, population_size = 40);
            attributes = clinical_presentation(incubation_period = 0.0),
            progression = recover(6.0),
            interventions = [
                ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.1), RecordOnly()), Shield(),
            ]
        )
        failed = 0
        for seed in 1:200
            state = simulate(shielded; n_initial = 4, max_time = 0.05, rng = StableRNG(hash(seed)))
            continue_with_infections!(
                shielded, state, Dict(:all => 3); max_time = 1.0, group = ind -> :all
            )
            people = individuals(state)
            met = Dict{Int, Vector{Tuple{Float64, Int}}}()
            for (from, contacts) in state.continuation.rts[1][2].kept, (id, t) in contacts
                is_infected(people[id]) && continue
                push!(get!(met, id, Tuple{Float64, Int}[]), (t, from))
            end
            failed += length(met)
            # A pair meets once, and only from the time of the protection.
            @test all(met) do (id, contacts)
                allunique(last.(contacts)) && first(minimum(contacts)) >= people[id].state[:shielded]
            end
            @test all(met) do (id, contacts)
                people[id].state[:trace_time] ≈ first(minimum(contacts)) + 0.1
            end
        end
        @test failed > 0
    end

    @testset "contacts with protected people are drawn and traced in a step" begin
        # Whether the protection starts before the pause, in the step or after it.
        for from in (0.0, 1.7, 2.5), action in (RecordOnly(), Quarantine(duration = Inf))
            protected = ModelSpec(
                HomogeneousProcess(transmission_rate = 0.8, population_size = 60);
                attributes = clinical_presentation(incubation_period = 0.0),
                progression = recover(4.0),
                interventions = [
                    ProtectedFrom(from), ContactTracing(OnSymptomOnset(), 0.7, Dirac(0.2), action),
                ]
            )
            seen(state) = (people = individuals(state); id -> !is_infected(people[id]) && is_immune(people[id]))
            function pairs_of(state)
                return [
                    (a, b) for (a, contacts) in state.continuation.rts[1][2].kept
                        for (b, t) in contacts if a != b && 1.0 < t <= 3.0 && seen(state)(b)
                ]
            end
            traced(state) = count(individuals(state)) do ind
                seen(state)(ind.id) && 1.2 < get(ind.state, :trace_time, Inf) <= 3.2
            end
            met, found = [Int[] for _ in 1:4], [Int[] for _ in 1:4]
            for seed in 1:300
                start = simulate(
                    protected; n_initial = 5, max_time = 1.0, rng = StableRNG(hash(seed))
                )
                start.continuation === nothing && continue
                whole = copy(start)
                simulate(protected, whole; max_time = 3.0)
                times = [i.infection_time for i in individuals(whole)]
                states = [whole]
                for (stops, simulated) in (([3.0], false), (1.5:0.5:3.0, false), ([1.5], true))
                    state, last_stop = copy(start), 1.0
                    for stop in stops
                        infections = Dict(:all => count(t -> last_stop < t <= stop, times))
                        continue_with_infections!(
                            protected, state, infections; max_time = stop, group = Returns(:all)
                        )
                        last_stop = stop
                    end
                    simulated && simulate(protected, state; max_time = 3.0)
                    push!(states, state)
                end
                any(state -> state.continuation === nothing, states) && continue
                for (k, state) in enumerate(states)
                    pairs = pairs_of(state)
                    k == 1 || @test allunique(pairs)
                    push!(met[k], length(pairs))
                    push!(found[k], traced(state))
                end
            end
            for counts in (met, found), k in 2:4
                error = sqrt((var(counts[1]) + var(counts[k])) / length(counts[1]))
                @test abs(mean(counts[k]) - mean(counts[1])) < 4 * error
            end
            @test sum(met[1]) > 150
        end
    end

    @testset "contacts with protected people come at the rate of the model" begin
        # Few people who meet often. Each pair has its first contact after the protection
        # at a constant rate, whatever would have happened before it.
        offers = NTuple{3, Int}[]
        few(protection) = ModelSpec(
            HomogeneousProcess(transmission_rate = 6.0, population_size = 12);
            attributes = clinical_presentation(incubation_period = 0.0),
            progression = recover(50.0),
            interventions = [
                NotesCases(
                    ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.1), RecordOnly()), offers
                ), protection,
            ]
        )
        # The contacts with people protected from `since`, as the number, its expectation and
        # its variance. The pairs in `apart` are left out.
        function contacts_after(state, since, stop, apart = ())
            people, route = individuals(state), state.continuation.rts[1][2]
            rate = only(route.route.rate)
            met, expected, spread = 0, 0.0, 0.0
            for case in people, person in people
                (is_infected(case) && !is_infected(person)) || continue
                (case.id, person.id) in apart && continue
                from = max(since(person), case.infection_time)
                from < stop || continue
                p = 1 - exp(-rate * (stop - from))
                met += any(c -> c[1] == person.id, get(route.kept, case.id, ()))
                expected += p
                spread += p * (1 - p)
            end
            return met, expected, spread
        end
        total(results) = reduce((a, b) -> a .+ b, results)

        # Protection that begins within the step, known before it.
        shielded = few(ProtectedFrom(1.0))
        met, expected, spread = total(
            map(1:1000) do seed
                state = simulate(shielded; n_initial = 2, max_time = 0.01, rng = StableRNG(hash(seed)))
                continue_with_infections!(
                    shielded, state, Dict(:all => 0); max_time = 2.0, group = Returns(:all)
                )
                contacts_after(state, ind -> is_immune(ind) ? 1.0 : Inf, 2.0)
            end
        )
        @test abs(met - expected) < 4 * sqrt(spread)

        # Protection that makes a draw fail. The failed contact itself is certain. It is the
        # first one with its person, before the step has infected anyone. Count the others.
        shielded = few(Shield())
        failed = 0
        met, expected, spread = total(
            map(1:2500) do seed
                state = simulate(shielded; n_initial = 2, max_time = 0.01, rng = StableRNG(hash(seed)))
                before = state.cumulative_cases
                empty!(offers)
                continue_with_infections!(
                    shielded, state, Dict(:all => 1); max_time = 1.0, group = Returns(:all)
                )
                first_of = Dict{Int, Int}()
                for (cases, from, id) in offers
                    cases == before && !is_infected(individuals(state)[id]) &&
                        get!(first_of, id, from)
                end
                failed += length(first_of)
                apart = Set((from, id) for (id, from) in first_of)
                contacts_after(
                    state, ind -> haskey(first_of, ind.id) ? ind.state[:shielded] : Inf, 1.0,
                    apart
                )
            end
        )
        @test failed > 100
        @test abs(met - expected) < 4 * sqrt(spread)
    end

    @testset "an infection that no draw allows is refused at the first" begin
        # Protection holds from the start, or from a time within the step known before it.
        for at in (-Inf, 1.7)
            # Every draw of a step lists the hazards again.
            listings = Ref(0)
            counted = ModelSpec(
                HomogeneousProcess(
                    transmission_rate = 0.5, population_size = 40, from = :infectious
                );
                attributes = clinical_presentation(incubation_period = 0.0),
                progression = [
                    Transition(:infectious; from = :infection, delay = 0.5),
                    Transition(:recovered; from = :infection, delay = 6.0, terminal = true),
                ],
                interventions = [
                    ContactTracing(OnSymptomOnset(), 0.5, Dirac(0.5), RecordOnly()),
                    CountsListings(listings, at),
                ]
            )
            state = simulate(counted; n_initial = 4, max_time = 1.0, rng = StableRNG(1))
            people = individuals(state)
            case = first(i.id for i in people if is_infected(i))
            open = [i.id for i in people if !is_infected(i) && !is_immune(i)]
            immune = first(i.id for i in people if !is_infected(i) && is_immune(i))
            function listings_of(given; accepted = false)
                listings[] = 0
                step() = continue_with_infections!(counted, copy(state), given; max_time = 3.0)
                accepted ? step() : @test_throws ArgumentError step()
                return listings[]
            end
            first_one = (id = open[1], time = 1.2, infector = case)
            once = listings_of([first_one]; accepted = true)
            # The person is protected, whoever infects them.
            @test listings_of([(id = immune, time = 1.8, infector = case)]) < 3once
            @test listings_of([first_one, (id = immune, time = 2.0, infector = open[1])]) < 3once
            # Someone infected in the step is not infectious yet.
            @test listings_of([first_one, (id = open[2], time = 1.5, infector = open[1])]) < 3once
        end
    end

    @testset "a given infection is not refused for protection the step draws" begin
        # A trace without a delay protects the person from the contact it follows, in the draws
        # where the tracer finds them.
        protecting = ModelSpec(
            HomogeneousProcess(transmission_rate = 1.0, population_size = 10);
            attributes = clinical_presentation(incubation_period = 0.0),
            progression = recover(6.0),
            interventions = [
                ContactTracing(OnSymptomOnset(), 0.5, Dirac(0.0), RecordOnly()),
                ProtectsTraced(),
            ]
        )
        steps = 0
        for seed in 1:200
            state = simulate(protecting; n_initial = 1, max_time = 0.1, rng = StableRNG(hash(seed)))
            state.continuation === nothing && continue
            people = individuals(state)
            case = findfirst(is_infected, people)
            a, b = Iterators.take(findall(!is_infected, people), 2)
            # Protected before the pause, so rightly refused.
            get(people[b].state, :trace_time, Inf) <= 0.1 && continue
            given = [(id = a, time = 0.2, infector = case), (id = b, time = 3.0, infector = a)]
            continue_with_infections!(protecting, state, given; max_time = 3.5)
            steps += 1
            @test individuals(state)[b].parent_id == a
        end
        @test steps > 100
    end

    @testset "a run without an end keeps the contacts of a window without an end" begin
        # Without recovery a case meets everyone at the rate of the model, so each of the
        # others traces them 0.1 days after a contact that takes a mean of `n / rate` days.
        endless = ModelSpec(
            HomogeneousProcess(transmission_rate = 1.0, population_size = 6);
            attributes = clinical_presentation(incubation_period = 0.0),
            interventions = [ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.1), RecordOnly())]
        )
        traced_at(state, ids) = [individuals(state)[id].state[:trace_time] for id in ids]
        whole, stepped = Float64[], Float64[]
        for seed in 1:1000
            state = simulate(endless; n_initial = 5, max_time = 0.3, rng = StableRNG(hash(seed)))
            state.continuation === nothing && continue
            old = [i.id for i in individuals(state) if is_infected(i)]
            run_on = simulate(endless, copy(state); max_time = Inf)
            append!(whole, traced_at(run_on, old))
            continue_with_infections!(
                endless, state, Dict(:all => 1); max_time = 0.6, group = Returns(:all)
            )
            simulate(endless, state; max_time = Inf)
            append!(stepped, traced_at(state, old))
        end
        @test length(stepped) > 1000
        @test mean(stepped) < 1.3 * mean(whole)
    end

    @testset "infections are given under source tracing with a capacity" begin
        source = SourceTracing(OnSymptomOnset(), 1.0, Dirac(0.1), Quarantine(duration = Inf))
        for limited in (
                CapacityConstrained(source; budget_per_period = 50),
                HeldCapacity(source; capacity = 50),
            )
            rationed = ModelSpec(
                HomogeneousProcess(transmission_rate = 0.3, population_size = 60);
                attributes = clinical_presentation(incubation_period = 0.0),
                progression = recover(6.0), interventions = [limited]
            )
            for seed in 1:10
                state = simulate(rationed; n_initial = 3, max_time = 0.2, rng = StableRNG(seed))
                people = individuals(state)
                infector = findlast(is_infected, people)
                target = findfirst(!is_infected, people)
                continue_with_infections!(
                    rationed, state, [(id = target, time = 0.5, infector = infector)];
                    max_time = 1.0
                )
                people = individuals(state)
                @test people[target].parent_id == infector
                @test people[infector].state[:trace_time] <= 0.6 + 1.0e-9
            end
        end
    end

    @testset "a quarantine that ends a window without an end keeps its earlier contacts" begin
        # Without recovery a case's contacts are drawn only up to the pause. A quarantine due
        # after it then ends the window.
        traced = ModelSpec(
            HomogeneousProcess(transmission_rate = 1.0, population_size = 30);
            attributes = clinical_presentation(incubation_period = 0.0),
            interventions = [
                ContactTracing(
                    OnSymptomOnset(), 0.4, Dirac(0.8), Quarantine(duration = Inf)
                ),
            ]
        )
        function contacts_of(state, ids, among)
            people, kept = individuals(state), state.continuation.rts[1][2].kept
            return sum(ids; init = 0) do id
                count(get(kept, id, ())) do (other, time)
                    other != id && other in among &&
                        0.5 < time < min(isolation_time(people[id]), 1.0)
                end
            end
        end
        whole, stepped = 0, 0
        for seed in 1:1000
            state = simulate(
                traced; n_initial = 10, max_time = 0.5, rng = StableRNG(hash(seed))
            )
            people = individuals(state)
            old = Set(i.id for i in people if is_infected(i))
            endless = Set(
                o.infector for o in state.continuation.buffers.openings if isinf(o.close_t)
            )
            closing = [
                id for id in old
                    if id in endless && 0.5 < isolation_time(people[id]) < Inf
            ]
            run_on = copy(state)
            simulate(traced, run_on; max_time = 1.0)
            infected = count(i -> 0.5 < i.infection_time <= 1.0, individuals(run_on))
            continue_with_infections!(
                traced, state, Dict(:all => infected); max_time = 1.0, group = Returns(:all)
            )
            whole += contacts_of(run_on, closing, old)
            stepped += contacts_of(state, closing, old)
        end
        @test whole > 50
        @test abs(stepped - whole) < 4 * sqrt(stepped + whole)
    end

    @testset "a case has contacts after a quarantine that ends its window" begin
        homebound(prevents_contact) = ModelSpec(
            HomogeneousProcess(transmission_rate = 1.0, population_size = 40);
            attributes = clinical_presentation(incubation_period = 0.0),
            progression = recover(6.0),
            interventions = [
                ContactTracing(OnSymptomOnset(), 0.5, Dirac(0.2), RecordOnly()),
                SourceTracing(
                    OnSymptomOnset(), 0.7, Dirac(0.2),
                    Quarantine(; duration = Inf, prevents_contact)
                ),
            ]
        )
        # Contacts from 1 to 2 of cases already quarantined, by whether the quarantine began
        # after the pause and whether the other person is a case by 2. Then those before the
        # infection of the other person.
        function met_in_quarantine(state)
            people, met = individuals(state), zeros(Int, 5)
            for (id, contacts) in state.continuation.rts[1][2].kept, (other, time) in contacts
                since = isolation_time(people[id])
                other != id && 1.0 < time <= 2.0 && since < time || continue
                infected = people[other].infection_time
                met[1 + (since > 1.0) + 2 * (infected <= 2.0)] += 1
                met[5] += since > 1.0 && time < infected <= 2.0
            end
            return met
        end
        for prevents_contact in (false, true)
            tracked = homebound(prevents_contact)
            whole, extra = Vector{Int}[], [Vector{Int}[], Vector{Int}[]]
            for seed in 1:1000
                start = simulate(tracked; n_initial = 5, max_time = 1.0, rng = StableRNG(hash(seed)))
                start.continuation === nothing && continue
                run_on = copy(start)
                simulate(tracked, run_on; max_time = 2.0)
                run_on.continuation === nothing && continue
                times = [i.infection_time for i in individuals(run_on)]
                push!(whole, met_in_quarantine(run_on))
                for (k, stops) in enumerate(([2.0], 1.25:0.25:2.0))
                    state, last_stop = copy(start), 1.0
                    for stop in stops
                        infections = Dict(:all => count(t -> last_stop < t <= stop, times))
                        continue_with_infections!(
                            tracked, state, infections; max_time = stop, group = Returns(:all)
                        )
                        last_stop = stop
                    end
                    push!(extra[k], met_in_quarantine(state) - last(whole))
                end
            end
            # A contact that a quarantine prevents is on record too, as the other person was
            # chosen when the case settled.
            for more in extra, j in 1:5
                gap = getindex.(more, j)
                @test abs(mean(gap)) < 4 * std(gap) / sqrt(length(gap))
            end
            @test all(>(50), sum(whole))
        end
    end

    @testset "a case quarantined through a contact of the step has its contacts traced" begin
        chained = ModelSpec(
            HomogeneousProcess(transmission_rate = 1.5, population_size = 40);
            attributes = clinical_presentation(incubation_period = 0.0, prob_asymptomatic = 0.5),
            progression = recover(6.0),
            interventions = [
                Isolation(delay = 0.5, duration = Inf),
                ContactTracing(OnIsolation(), 1.0, Dirac(0.1), Quarantine(duration = Inf)),
            ]
        )
        # The contacts of traced and isolated cases, and how many have no trace from them.
        function untraced(state)
            people, met, missed = individuals(state), 0, 0
            for (id, contacts) in state.continuation.rts[1][2].kept, (other, time) in contacts
                other != id && time <= 2.0 && is_traced(people[id]) &&
                    isolation_time(people[id]) < Inf || continue
                met += 1
                missed += !(id in get(people[other].state, :tracers, ()))
            end
            return [met, missed]
        end
        found = [0, 0]
        for seed in 1:200
            state = simulate(chained; n_initial = 5, max_time = 1.0, rng = StableRNG(hash(seed)))
            state.continuation === nothing && continue
            run_on = copy(state)
            simulate(chained, run_on; max_time = 2.0)
            infected = count(i -> 1.0 < i.infection_time <= 2.0, individuals(run_on))
            continue_with_infections!(
                chained, state, Dict(:all => infected); max_time = 2.0, group = Returns(:all)
            )
            found += untraced(state)
        end
        @test found[1] > 1000
        @test found[2] == 0
        # The same for the contacts drawn when a run without an end goes on.
        endless = ModelSpec(
            HomogeneousProcess(transmission_rate = 1.5, population_size = 40);
            attributes = clinical_presentation(incubation_period = 0.0, prob_asymptomatic = 0.5),
            interventions = chained.interventions
        )
        found = [0, 0]
        for seed in 1:200
            state = simulate(endless; n_initial = 5, max_time = 1.0, rng = StableRNG(hash(seed)))
            state.continuation === nothing && continue
            simulate(endless, state; max_time = 2.0)
            state.continuation === nothing || (found += untraced(state))
        end
        @test found[1] > 1000
        @test found[2] == 0
    end

    @testset "a given infection is not refused for what the step draws" begin
        traced = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.1, population_size = 40);
            attributes = clinical_presentation(incubation_period = 0.0),
            progression = recover(6.0),
            interventions = [
                ContactTracing(
                    OnSymptomOnset(), 0.5, Dirac(0.5), Quarantine(duration = Inf)
                ),
            ]
        )
        state = simulate(traced; n_initial = 6, max_time = 0.5, rng = StableRNG(hash(2)))
        run_on = copy(state)
        old = Set(i.id for i in individuals(state) if is_infected(i))
        simulate(traced, run_on; max_time = 3.0)
        given = [
            (id = i.id, time = i.infection_time, infector = i.parent_id)
                for i in individuals(run_on) if is_infected(i) && i.id ∉ old
        ]
        @test !isempty(given)
        for seed in 1:100
            step = copy(state)
            step.rng = StableRNG(hash(seed))
            continue_with_infections!(traced, step, given; max_time = 3.0)
            @test all(i -> individuals(step)[i.id].infection_time ≈ i.time, given)
        end
        # No draw allows an infection after the recovery of someone infected in the step.
        source = first(old)
        a, b = Iterators.take((i.id for i in individuals(state) if i.id ∉ old), 2)
        before = [i.infection_time for i in individuals(state)]
        @test_throws "infector $a is not infectious at time 7.5" continue_with_infections!(
            traced, state,
            [(id = a, time = 0.6, infector = source), (id = b, time = 7.5, infector = a)];
            max_time = 8.0
        )
        @test isequal([i.infection_time for i in individuals(state)], before)
    end

    @testset "a refused step draws no random number" begin
        followed = ModelSpec(
            HomogeneousProcess(transmission_rate = 1.0, population_size = 40);
            attributes = clinical_presentation(incubation_period = 0.0),
            progression = recover(6.0),
            interventions = [ContactTracing(OnSymptomOnset(), 0.5, Dirac(0.1), RecordOnly())]
        )
        state = simulate(followed; n_initial = 4, max_time = 1.0, rng = StableRNG(3))
        cases = findall(is_infected, individuals(state))
        well = findall(!is_infected, individuals(state))
        before = copy(state.rng)
        for impossible in (
                Dict(:all => 1000), Dict(:all => -1),
                [(id = well[1], time = 9.0, infector = cases[1])],
                [(id = cases[2], time = 1.2, infector = cases[1])],
                [(id = well[1], time = 1.2, infector = well[2])],
                [
                    (id = well[1], time = 1.2, infector = cases[1]),
                    (id = well[2], time = 9.0, infector = cases[1]),
                ],
            )
            @test_throws ArgumentError continue_with_infections!(
                followed, state, impossible; max_time = 1.5, group = ind -> :all
            )
            @test state.rng == before
        end
    end

    @testset "other blocks are refused" begin
        partial = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.6, population_size = 200);
            progression = recover(6.0), interventions = [PartialBlock()]
        )
        state = simulate(partial; n_initial = 3, max_time = 5.0, rng = StableRNG(1))
        @test_throws ArgumentError continue_with_infections!(
            partial, state, Dict(:a => 1); max_time = 6.0, group = group_of
        )
    end

    @testset "the level is the count over the summed hazard" begin
        # Two people, one infective: the rate of the pair is β/N = 1, so the hazard
        # equals the time at risk.
        small = ModelSpec(
            HomogeneousProcess(transmission_rate = 2.0, population_size = 2);
            progression = recover(100.0)
        )
        state = simulate(small; initial_cases = [1], max_time = 0.001, rng = StableRNG(2))
        levels = continue_with_infections!(
            small, state, Dict(:x => 1); max_time = 3.0, group = ind -> :x
        )
        infected_at = individuals(state)[2].infection_time
        @test levels.level[:x] ≈ 1 / (infected_at - 0.001)
    end

    @testset "the level averages one over counts drawn from the model" begin
        rng = StableRNG(8)
        levels = Float64[]
        for _ in 1:300
            base = simulate(model; n_initial = 4, max_time = 5.0, rng = rng)
            natural = simulate(model, copy(base); max_time = 6.0, rng = rng)
            counts = Dict(
                g => count(
                    ind -> is_infected(ind) && group_of(ind) == g &&
                        ind.infection_time > 5.0, individuals(natural)
                ) for g in (:a, :b)
            )
            lv = continue_with_infections!(
                model, copy(base), counts; max_time = 6.0, group = group_of
            )
            append!(levels, values(lv.level))
        end
        @test mean(filter(!isnan, levels)) ≈ 1 atol = 0.1
    end

    @testset "mixing groups, a calendar and isolation" begin
        by_band(ind) = ind.state[:age_band]
        mixing = ModelSpec(
            MixingProcess(;
                population = Population([50, 50]), mixing_by = (:age_band,),
                mixing = FrequencyDependent([2.0 0.5; 0.5 2.0]),
                calendar = Steps([2.0], [1.0, 2.0])
            );
            progression = recover(6.0),
            interventions = [Isolation(delay = Exponential(1.0), duration = Inf)]
        )
        for seed in 1:3
            state = simulate(mixing; n_initial = 3, max_time = 1.5, rng = StableRNG(seed))
            before = copy(linelist(state).id)
            levels = continue_with_infections!(
                mixing, state, Dict(1 => 2, 2 => 1); max_time = 3.0, group = by_band
            )
            new = filter(ind -> is_infected(ind) && ind.id ∉ before, individuals(state))
            @test count(ind -> by_band(ind) == 1, new) == 2
            @test count(ind -> by_band(ind) == 2, new) == 1
            @test all(>(0), values(levels.level))
        end
    end

    @testset "a tracing rule is asked when a case settles or is isolated by a trace" begin
        # When the first case settles nobody has traced it. It is traced later, as the source
        # of another case, which changes the answer for its contacts only by isolating it.
        not_blocking = Quarantine(duration = Inf, prevents_contact = false)
        for (rule, action, holds) in (
                (!PreviouslyTraced(), RecordOnly(), true), (!OnIsolation(), not_blocking, true),
                (PreviouslyTraced(), RecordOnly(), false), (PreviouslyTraced(), not_blocking, true),
            )
            rule_model = ModelSpec(
                HomogeneousProcess(transmission_rate = 1.0, population_size = 30);
                attributes = clinical_presentation(incubation_period = 0.0),
                progression = [Transition(:recovered; from = :infection, delay = 6.0, terminal = true)],
                interventions = [
                    ContactTracing(OnSymptomOnset() & rule, 1.0, Dirac(0.1), action),
                    SourceTracing(OnSymptomOnset(), 1.0, Dirac(0.2), action),
                ]
            )
            met = found = 0
            for seed in 1:100
                state = simulate(rule_model; n_initial = 1, max_time = 0.1, rng = StableRNG(hash(seed)))
                state.continuation === nothing && continue
                continue_with_infections!(rule_model, state, Dict(:all => 1); max_time = 1.0, group = Returns(:all))
                state = copy(state)
                simulate(rule_model, state; max_time = 1.5)
                state.continuation === nothing && continue
                people = individuals(state)
                first_case = only(i.id for i in people if i.infection_time == 0)
                is_traced(people[first_case]) || continue
                found += 1
                for (id, t) in state.continuation.rts[1][2].kept[first_case]
                    t <= 1.5 && id != first_case || continue
                    met += 1
                    @test (first_case in get(people[id].state, :tracers, Int[])) == holds
                end
                rule isa EpiBranch.NoneOf || continue
                # The cases it infected were traced before they settled, so the rule never
                # held for them.
                never = [i.id for i in people if is_infected(i) && i.parent_id == first_case]
                for person in people
                    is_infected(person) || @test isdisjoint(get(person.state, :tracers, Int[]), never)
                end
            end
            @test met > 100
            @test found > 20
        end
    end

    @testset "contacts after a step follow the protection of the model that continues" begin
        contact_model(ivs...) = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.8, population_size = 60);
            attributes = clinical_presentation(incubation_period = 0.0),
            progression = [Transition(:recovered; from = :infection, delay = 6.0, terminal = true)],
            interventions = [ContactTracing(OnSymptomOnset(), 0.5, Dirac(0.1), RecordOnly()), ivs...]
        )
        shielded, open_to_all = contact_model(Immune()), contact_model()
        new_cases(state, from) = count(i -> i.infection_time > from, individuals(state))
        # Step through `models`, or run without a step under `shielded`, then continue.
        function run_through(seed, models, last_model)
            state = simulate(shielded; n_initial = 5, max_time = 1.0, rng = StableRNG(hash(seed)))
            state.continuation === nothing && return nothing
            stepped = copy(state)
            for (k, step_model) in enumerate(models)
                before, now = 1.0 + 0.2 * (k - 1), 1.0 + 0.2 * k
                simulate(shielded, state; max_time = now)
                continue_with_infections!(
                    step_model, stepped, Dict(:all => new_cases(state, before));
                    max_time = now, group = Returns(:all)
                )
            end
            foreach(s -> simulate(last_model, s; max_time = 3.0), (state, stepped))
            any(s -> s.continuation === nothing, (state, stepped)) && return nothing
            return state, stepped
        end
        contacts(state) = [
            (from, id) for (from, met) in state.continuation.rts[1][2].kept
                for (id, t) in met if t <= 3.0
        ]
        agree(x, y) = abs(mean(x) - mean(y)) < 4 * sqrt(var(x) / length(x) + var(y) / length(y))

        # Protection that ends after the step: the people it covered can be infected.
        runs = filter(!isnothing, [run_through(seed, (shielded,), open_to_all) for seed in 1:300])
        cases(state) = count(is_infected, individuals(state))
        traced_people(state) = count(is_traced, individuals(state))
        for summary in (cases, traced_people, length ∘ contacts)
            @test agree(summary.(first.(runs)), summary.(last.(runs)))
        end
        @test all(allunique ∘ contacts ∘ last, runs)

        # Protection that ends for one step and returns: the contacts of the first cases with
        # the people it covers are drawn again.
        runs = filter(
            !isnothing, [run_through(seed, (shielded, open_to_all, shielded), shielded) for seed in 1:300]
        )
        function late(state)
            people = individuals(state)
            return sum(state.continuation.rts[1][2].kept) do (from, met)
                people[from].infection_time == 0 || return 0
                return count(((id, t),) -> 1.4 < t <= 3.0 && !is_infected(people[id]), met)
            end
        end
        @test agree(late.(first.(runs)), late.(last.(runs)))
    end

    @testset "infectious from onset" begin
        steps = [
            Transition(:onset; from = :infection, delay = Gamma(2, 1)),
            Transition(:recovered; from = :onset, delay = 6.0, terminal = true),
        ]
        model = ModelSpec(
            NetworkProcess(
                [[mod1(i + d, 200) for d in (-2, -1, 1, 2)] for i in 1:200],
                Exponential(5.0); from = :onset, until = (:recovered,)
            );
            progression = steps
        )
        for seed in 1:30
            state = simulate(model; n_initial = 3, max_time = 4.0, rng = StableRNG(seed))
            n = state.cumulative_cases
            continue_with_infections!(
                model, state, Dict(1 => 2); max_time = 5.0, group = ind -> 1
            )
            @test state.cumulative_cases == n + 2
        end
    end
end

@testset "continue_with_infections! returns the hazard of a group with no infections" begin
    n = 200
    adjacency = [[mod1(i - 1, n), mod1(i + 1, n), mod1(i + 7, n), mod1(i - 7, n)] for i in 1:n]
    model = ModelSpec(
        NetworkProcess(adjacency, Exponential(5.0));
        progression = [Transition(:recovered; from = :infection, delay = 6.0, terminal = true)]
    )
    state = simulate(model; n_initial = 5, max_time = 4.0, rng = StableRNG(1))
    zero_run = continue_with_infections!(
        model, copy(state), Dict(:all => 0);
        max_time = 5.0, group = ind -> :all
    )
    @test zero_run.level[:all] == 0.0
    # Each infected person stays infectious past day 5, so each of their contacts with
    # someone uninfected adds the exponential rate of 1/5 over the whole step.
    at_pause = individuals(state)
    reference(infectors, at_risk = Returns(true)) = sum(
        (5.0 - max(4.0, t)) / 5 for (i, t) in infectors
            for j in adjacency[i] if !is_infected(at_pause[j]) && at_risk(j);
        init = 0.0
    )
    infected = [(i.id, i.infection_time) for i in at_pause if is_infected(i)]
    @test zero_run.hazard[:all] ≈ reference(infected)
    one = continue_with_infections!(
        model, copy(state), Dict(:all => 1); max_time = 5.0, group = ind -> :all
    )
    @test one.hazard[:all] > 0
    @test one.level[:all] ≈ 1 / one.hazard[:all]
    # A group left out of the counts. Every neighbour of an odd id is even, so the
    # one person infected in the step adds contacts with the group left out, from
    # their time of infection.
    parity = ind -> isodd(ind.id) ? :odd : :even
    left_out_state = copy(state)
    left_out = continue_with_infections!(
        model, left_out_state, Dict(:odd => 1); max_time = 5.0, group = parity
    )
    after = individuals(left_out_state)
    new = only(i for i in after if is_infected(i) && !is_infected(at_pause[i.id]))
    even(infectors) = reference(infectors, iseven)
    added = even([(new.id, new.infection_time)])
    @test added > 0
    @test left_out.hazard[:even] ≈ even(infected) + added
    @test left_out.level[:even] == 0.0
    # A step with no given infections.
    halves = ind -> ind.id <= n ÷ 2 ? :low : :high
    high(infectors) = reference(infectors, >(n ÷ 2))
    none = NamedTuple{(:id, :time, :infector), Tuple{Int, Float64, Int}}[]
    empty_step = continue_with_infections!(model, copy(state), none; max_time = 5.0)
    @test empty_step.level[:all] == 0.0
    @test empty_step.hazard[:all] ≈ zero_run.hazard[:all]
    by_half = continue_with_infections!(
        model, copy(state), none; max_time = 5.0, group = halves
    )
    @test by_half.hazard[:low] + by_half.hazard[:high] ≈ zero_run.hazard[:all]
    @test by_half.hazard[:high] ≈ high(infected)
end

@testset "continue_with_infections! leaves out a group whose contacts open after the step" begin
    steps = [
        Transition(:onset; from = :infection, delay = 2.0),
        Transition(:recovered; from = :onset, delay = 6.0, terminal = true),
    ]
    model = ModelSpec(
        MixingProcess(;
            population = Population([60, 60]), mixing_by = (:age_band,),
            mixing = FrequencyDependent([2.0 0.5; 0.5 2.0]),
            from = :onset, until = (:recovered,)
        );
        progression = steps
    )
    band = ind -> ind.state[:age_band]
    state = simulate(model; n_initial = 3, max_time = 0.5, rng = StableRNG(1))
    # Nobody is infectious before day 2, so no group is at risk by day 1.
    early = continue_with_infections!(
        model, copy(state), Dict{Int, Int}(); max_time = 1.0, group = band
    )
    @test isempty(early.hazard) && isempty(early.level)
    @test early.level isa Dict{Any, Float64}
    named = continue_with_infections!(
        model, copy(state), Dict(1 => 0); max_time = 1.0, group = band
    )
    @test named.hazard == Dict(1 => 0.0) && isnan(named.level[1])
    later = continue_with_infections!(
        model, copy(state), Dict{Int, Int}(); max_time = 3.0, group = band
    )
    @test Set(keys(later.hazard)) == Set((1, 2))
    @test all(>(0), values(later.hazard)) && all(==(0), values(later.level))
end

@testset "continue_with_infections! infectious from onset on a mixing model" begin
    steps = [
        Transition(:onset; from = :infection, delay = Gamma(2, 1)),
        Transition(:recovered; from = :onset, delay = 6.0, terminal = true),
    ]
    model = ModelSpec(
        MixingProcess(;
            population = Population([60, 60]), mixing_by = (:age_band,),
            mixing = FrequencyDependent([2.0 0.5; 0.5 2.0]),
            from = :onset, until = (:recovered,)
        );
        progression = steps
    )
    for seed in 1:30
        state = simulate(model; n_initial = 3, max_time = 1.5, rng = StableRNG(seed))
        before = copy(linelist(state).id)
        continue_with_infections!(
            model, state, Dict(1 => 2, 2 => 1); max_time = 3.0, group = ind -> ind.state[:age_band]
        )
        new = filter(ind -> is_infected(ind) && ind.id ∉ before, individuals(state))
        @test length(new) == 3
        for ind in new
            parent = individuals(state)[ind.parent_id]
            @test ind.infection_time > EpiBranch.onset_time(parent)
        end
    end
end

@testset "the stored state of a paused network run stays small over many steps" begin
    adjacency = [[mod1(i - 1, 400), mod1(i + 1, 400), mod1(i + 7, 400)] for i in 1:400]
    model = ModelSpec(
        NetworkProcess(adjacency, Exponential(3.0); until = (:recovered,));
        progression = [Transition(:recovered; from = :infection, delay = 4.0, terminal = true)]
    )
    state = simulate(model; n_initial = 5, max_time = 1.0, rng = StableRNG(3))
    n0 = count(is_infected, individuals(state))
    for day in 2:40
        continue_with_infections!(
            model, state, Dict(1 => 1); max_time = Float64(day), group = ind -> 1
        )
    end
    infected = count(is_infected, individuals(state))
    @test infected == n0 + 39
    @test length(state.continuation.buffers.openings) <= infected + 3
    # The state holds the open infectors for the next step to read.
    listed = state.continuation.transmission.infectors
    @test all(i -> is_infected(individuals(state)[i]), listed)
    @test length(listed) < infected
    @test allunique(listed)
end

@testset "continue_with_infections! places many infections under tracing and ring vaccination" begin
    n = 50_000
    adjacency = [[mod1(i + d, n) for d in (-3, -2, -1, 1, 2, 3, 50)] for i in 1:n]
    progression = [
        Transition(:onset; from = :infection, delay = Gamma(2, 2)),
        Transition(:recovered; from = :onset, delay = 8.0, terminal = true),
    ]
    tracing = ContactTracing(OnSymptomOnset(), 0.7, Dirac(3.0), FlagOnly(follow_up = 21.0))
    ring = RingVaccination(
        leaky_efficacy = 1.0, all_or_nothing_efficacy = 1.0, coverage = 0.8,
        delay_to_immunity = 10.0
    )
    model = ModelSpec(
        NetworkProcess(adjacency, Exponential(20.0); from = :onset, until = (:recovered,));
        progression, interventions = [tracing, ring]
    )
    state = simulate(model; n_initial = 300, max_time = 4.0, rng = StableRNG(1))
    n0 = count(is_infected, individuals(state))
    continue_with_infections!(model, state, Dict(1 => 40); max_time = 5.0, group = person -> 1)
    @test count(is_infected, individuals(state)) == n0 + 40
end

@testset "continue_with_infections! refuses a count above the people at risk at once" begin
    n = 2000
    adjacency = [i == 1 ? collect(2:6) : (i <= 6 ? [1] : Int[]) for i in 1:n]
    model = ModelSpec(
        NetworkProcess(adjacency, Exponential(5.0));
        progression = [Transition(:recovered; from = :infection, delay = 30.0, terminal = true)]
    )
    paused() = simulate(model; initial_cases = [1], max_time = 1.0, rng = StableRNG(1))
    state = paused()
    open = 5 - (state.cumulative_cases - 1)
    @test_throws ArgumentError continue_with_infections!(
        model, state, Dict(:all => open + 1); max_time = 2.0, group = Returns(:all)
    )
    err = try
        continue_with_infections!(
            model, state, Dict(:all => open + 1); max_time = 2.0, group = Returns(:all)
        )
    catch e
        e
    end
    @test occursin("at most $open", err.msg)
    @test state.cumulative_cases == paused().cumulative_cases

    result = continue_with_infections!(
        model, state, Dict(:all => open); max_time = 2.0, group = Returns(:all)
    )
    @test result.at_risk == Dict(:all => open)
    @test keys(result.at_risk) == keys(result.hazard)

    chain = [i == 1 ? [2] : (i == 2 ? [1, 3] : (i == 3 ? [2] : Int[])) for i in 1:n]
    chained = ModelSpec(
        NetworkProcess(chain, Exponential(5.0));
        progression = [Transition(:recovered; from = :infection, delay = 30.0, terminal = true)]
    )
    cstate = simulate(chained; initial_cases = [1], max_time = 1.0, rng = StableRNG(3))
    result = continue_with_infections!(
        chained, cstate, Dict(:all => 2); max_time = 40.0, group = Returns(:all)
    )
    @test result.at_risk == Dict(:all => 1)
end

@testset "continue_with_infections! refuses a count above the people at risk under mass action" begin
    model = ModelSpec(
        HomogeneousProcess(transmission_rate = 0.6, population_size = 30);
        progression = [Transition(:recovered; from = :infection, delay = 6.0, terminal = true)]
    )
    group_of(ind) = ind.id <= 10 ? :a : :b
    state = simulate(model; n_initial = 3, max_time = 1.0, rng = StableRNG(2))
    cases = state.cumulative_cases
    err = try
        continue_with_infections!(
            model, state, Dict(:a => 11); max_time = 2.0, group = group_of
        )
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("group :a", err.msg)
    @test state.cumulative_cases == cases

    result = continue_with_infections!(
        model, state, Dict(:a => 2, :b => 2); max_time = 2.0, group = group_of
    )
    @test result.at_risk[:a] <= 10
    @test result.at_risk[:b] <= 20
    @test keys(result.at_risk) == keys(result.hazard)
end

# At file level because a step works on a copy of the state, which would copy a counter
# captured by the calendar.
const CALENDAR_CALLS = Ref(0)
counted_calendar(t) = (CALENDAR_CALLS[] += 1; 1 + 0.7 * sin(2t))

@testset "a step under a plain function calendar inverts it only for its contacts" begin
    model = ModelSpec(
        HomogeneousProcess(
            transmission_rate = 0.8, population_size = 100,
            calendar = counted_calendar
        );
        attributes = clinical_presentation(incubation_period = 1.0),
        progression = [Transition(:recovered; from = :infection, delay = 6.0, terminal = true)],
        interventions = [ContactTracing(OnSymptomOnset(), 0.6, Exponential(1.0), FlagOnly())]
    )
    for seed in 1:3
        state = simulate(model; n_initial = 5, max_time = 2.0, rng = StableRNG(hash(seed)))
        CALENDAR_CALLS[] = 0
        continue_with_infections!(
            model, state, Dict(1 => 0); max_time = 2.5, group = Returns(1)
        )
        @test CALENDAR_CALLS[] > 0
        # Inverting the draw of every person takes about a million per case.
        @test CALENDAR_CALLS[] < 20_000 * state.cumulative_cases
    end
end

# Tracing rules that read the contact, or how many cases there have been.
struct ContactIsCase <: EpiBranch.TraceEligibility end
EpiBranch.is_eligible(::ContactIsCase, infector, contact, state) = is_infected(contact)
struct AfterTwentyCases <: EpiBranch.TraceEligibility end
EpiBranch.is_eligible(::AfterTwentyCases, infector, contact, state) = state.cumulative_cases >= 20

@testset "a rule is asked about the case as it is now for contacts drawn before" begin
    traced(state) = count(is_traced, individuals(state))
    result(state) = [
        (i.infection_time, get(i.state, :trace_time, Inf), get(i.state, :tracers, Int[]))
            for i in individuals(state)
    ]
    for reads in (ContactIsCase(), AfterTwentyCases()), depth in 1:2
        rule = OnSymptomOnset() & !PreviouslyTraced() & reads
        quarantine = Quarantine(duration = Inf)
        rule_model = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.35, population_size = 150);
            attributes = clinical_presentation(incubation_period = 2.0),
            progression = [Transition(:recovered; from = :infection, delay = 8.0, terminal = true)],
            interventions = [
                ContactTracing(rule, 0.7, Exponential(1.0), quarantine; depth),
                SourceTracing(OnSymptomOnset(), 0.7, Exponential(1.0), quarantine),
            ]
        )
        run(seed; kwargs...) =
            simulate(rule_model; n_initial = 3, rng = StableRNG(hash(seed)), kwargs...)
        difference = map(1:100) do seed
            whole = run(seed)
            # A `max_time` that is never reached changes nothing.
            @test isequal(result(run(seed; max_time = 1000.0)), result(whole))
            step = run(seed; max_time = 4.0)
            if step.continuation !== nothing
                continue_with_infections!(
                    rule_model, step, Dict(:all => 0); max_time = 4.1, group = Returns(:all)
                )
                step.continuation === nothing || simulate(rule_model, step; max_time = 1000.0)
            end
            traced(step) - traced(whole)
        end
        @test abs(mean(difference)) < 4 * std(difference) / sqrt(length(difference))
    end
end

@testset "a step asks a schedule as each case settled" begin
    tracing(action) = ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.1), action)
    scheduled_model(schedule, action) = ModelSpec(
        HomogeneousProcess(transmission_rate = 0.8, population_size = 40);
        attributes = clinical_presentation(incubation_period = 0.0),
        progression = [
            Transition(:recovered; from = :infection, delay = 5.0, terminal = true),
            Reporting(probability = 0.8, delay = Exponential(0.3)),
        ],
        interventions = [schedule(tracing(action))]
    )
    # The infections of an uninterrupted run, given to a step.
    function whole_and_step(model, seed)
        paused = simulate(model; n_initial = 4, max_time = 1.0, rng = StableRNG(hash(seed)))
        paused.continuation === nothing && return nothing
        whole = copy(paused)
        whole.rng = StableRNG(hash((seed, 1)))
        simulate(model, whole; max_time = 2.0)
        infections = [
            (id = i.id, time = i.infection_time, infector = i.parent_id)
                for i in individuals(whole) if 1 < i.infection_time <= 2
        ]
        step = copy(paused)
        step.rng = StableRNG(hash((seed, 2)))
        continue_with_infections!(model, step, infections; max_time = 2.0)
        return whole, step
    end

    # Tracing cases that settled before the schedule opened would quarantine infectors.
    model = scheduled_model(
        iv -> Scheduled(iv; start_after = Infections(6)), Quarantine(duration = Inf)
    )
    @test all(1:60) do seed
        try
            whole_and_step(model, seed)
            true
        catch e
            e isa ArgumentError || rethrow()
            false
        end
    end

    traced(state) = count(i -> get(i.state, :trace_time, Inf) <= 2, individuals(state))
    for schedule in (
            iv -> Scheduled(iv; start_after = Infections(12)),
            iv -> Scheduled(iv, s -> s.cumulative_cases >= 12),
            iv -> Scheduled(iv; start_after = ReportedCases(8)),
            iv -> Scheduled(iv; start_after = EpiBranch.After(Infections(6), 0.4)),
            iv -> Scheduled(iv; start_after = EpiBranch.After(ReportedCases(5), 0.3)),
        )
        runs = filter(
            !isnothing, [whole_and_step(scheduled_model(schedule, RecordOnly()), k) for k in 1:300]
        )
        difference = [traced(step) - traced(whole) for (whole, step) in runs]
        @test abs(mean(difference)) < 4 * std(difference) / sqrt(length(difference))
        @test sum(traced(whole) for (whole, _) in runs) > 0
    end
end

@testset "contacts after a step end where an earlier case's trace ends the window" begin
    quarantine = Quarantine(duration = Inf)
    slow(action; kwargs...) = ContactTracing(
        OnSymptomOnset(), 0.7, Exponential(0.5), action; kwargs...
    )
    fast(rule, probability) = ContactTracing(rule, probability, Dirac(0.1), quarantine)
    outbreak(rate, incubation_period, interventions...) = ModelSpec(
        HomogeneousProcess(transmission_rate = rate, population_size = 60);
        attributes = clinical_presentation(; incubation_period, prob_asymptomatic = 0.3),
        interventions = collect(EpiBranch.AbstractIntervention, interventions),
        progression = [Transition(:recovered; from = :infection, delay = 5.0, terminal = true)]
    )
    onset = Gamma(2.0, 0.7)
    models = (
        outbreak(0.9, onset, slow(quarantine)),
        outbreak(0.9, onset, slow(Quarantine(duration = Inf, prevents_contact = false))),
        outbreak(0.9, onset, slow(quarantine; depth = 2)),
        outbreak(0.9, onset, Isolation(delay = 1.0, duration = Inf), slow(FlagOnly())),
        outbreak(1.5, 0.5, fast(OnSymptomOnset(), 0.5)),
        # A trace that isolates a case leads to further traces.
        outbreak(1.5, 0.3, fast(OnSymptomOnset(), 0.3), fast(OnIsolation(), 1.0)),
    )
    # Contacts of cases after their isolation: those by day 3, and later ones with people not
    # infected by then.
    function met_in_isolation(state)
        people, met = individuals(state), [0, 0]
        for (id, contacts) in state.continuation.rts[1][2].kept, (other, time) in contacts
            other != id && time > max(1.0, isolation_time(people[id])) || continue
            time <= 3.0 ? (met[1] += 1) : (met[2] += !is_infected(people[other]))
        end
        return met
    end
    function in_steps(model, start, times, stops, seed)
        state, last_stop = copy(start), 1.0
        state.rng = StableRNG(hash((seed, length(stops))))
        for stop in stops
            infections = Dict(:all => count(t -> last_stop < t <= stop, times))
            continue_with_infections!(
                model, state, infections; max_time = stop, group = Returns(:all)
            )
            last_stop = stop
        end
        return simulate(model, state; max_time = nextfloat(3.0))
    end
    for model in models, stops in ([3.0], 1.25:0.25:3.0)
        whole, extra = Vector{Int}[], Vector{Int}[]
        for seed in 1:250
            start = simulate(model; n_initial = 4, max_time = 1.0, rng = StableRNG(hash(seed)))
            start.continuation === nothing && continue
            run_on = copy(start)
            simulate(model, run_on; max_time = nextfloat(3.0))
            run_on.continuation === nothing && continue
            times = [i.infection_time for i in individuals(run_on)]
            stepped = try
                in_steps(model, start, times, stops, seed)
            catch e
                # Quarantine can leave the step too few people to infect.
                e isa ArgumentError || rethrow()
                continue
            end
            stepped.continuation === nothing && continue
            push!(whole, met_in_isolation(run_on))
            push!(extra, met_in_isolation(stepped) - last(whole))
        end
        @test length(whole) > 225
        for k in 1:2
            gap = getindex.(extra, k)
            @test abs(mean(gap)) < 4 * std(gap) / sqrt(length(gap))
            @test sum(getindex.(whole, k)) > 0
        end
    end
end
