using Distributions
using Statistics
using StableRNGs

struct ContinuationAction <: EpiBranch.AbstractIntervention end
EpiBranch.needs_contacts(::ContinuationAction) = false
EpiBranch.discovers_actions(::ContinuationAction) = true
function EpiBranch.intervention_actions(::ContinuationAction, state, candidates)
    return [
        EpiBranch.InterventionAction(
            ind, 10.0, (person, at, st) -> (person.state[:continued_action] = at)
        ) for ind in candidates
    ]
end
function EpiBranch.action_candidates(
        ::ContinuationAction, state, current, traced, is_pending, members, contacts
    )
    return current.infection_time == 0.0 ? [individuals(state)[1]] : Individual[]
end

# A tiny observation model that only counts how often it ran, to check that
# a continued run never applies it (see "no observation on continuation"
# below).
struct CountingObservation <: EpiBranch.ObservationModel
    counter::Vector{Int}
end
CountingObservation() = CountingObservation([0])
function EpiBranch.apply_observation!(o::CountingObservation, state, rng)
    o.counter[1] += 1
    return state
end

# A route that proposes its own contacts (`proposes_own_contacts`) and can
# leave some pending past a time limit (`pending_beyond`), exactly as
# `EpiBranch.MassAction` does, but without `EpiBranch.resume_route!`: a
# third-party route that implements the public seam without knowing it also
# needs this private one (see "a continuation whose route cannot resume is
# refused" below). It forwards every call to a real `MassAction`.
struct _UnresumableMassAction
    inner::EpiBranch.MassAction
end
(r::_UnresumableMassAction)(infector_id, state) = r.inner(infector_id, state)
EpiBranch.proposes_own_contacts(::_UnresumableMassAction) = true
EpiBranch.route_pair_kernel(r::_UnresumableMassAction, infector_id, target_id, state) =
    EpiBranch.route_pair_kernel(r.inner, infector_id, target_id, state)
function EpiBranch.propose_along(
        r::_UnresumableMassAction, infector_id, state, open_t, close_t, capped, traits
    )
    return EpiBranch.propose_along(r.inner, infector_id, state, open_t, close_t, capped, traits)
end
EpiBranch.pending_beyond(r::_UnresumableMassAction, state, reinfects::Bool) =
    EpiBranch.pending_beyond(r.inner, state, reinfects)

# A homogeneous population whose infectious window never closes (`until =
# ()`), raced over `_UnresumableMassAction` instead of mass action directly.
struct NoResumeHomogeneous <: EpiBranch.TransmissionModel
    population_size::Int
    transmission_rate::Float64
end
EpiBranch.population_size(m::NoResumeHomogeneous) = m.population_size
function EpiBranch.simulate_once(
        model::NoResumeHomogeneous, sim_opts::EpiBranch.SimOpts;
        interventions, attributes, progression, observation, recorder, rng
    )
    N = model.population_size
    β = model.transmission_rate
    state = EpiBranch.new_state(model, progression, attributes, rng)
    EpiBranch.add_individuals!(state, N, interventions)
    members = collect(1:N)
    EpiBranch.sellke_race!(
        state, members, rng, sim_opts;
        seeding = EpiBranch.RaceSeeding((best, _, _) -> (best[1:(sim_opts.n_initial)] .= 0)),
        routes = (
            EpiBranch.RaceRoute(
                _UnresumableMassAction(
                    EpiBranch.MassAction(state, members; rate = (_, _) -> β / N)
                ); from = EpiBranch.infectious_from(progression), until = ()
            ),
        ),
        interventions,
        risks = EpiBranch.transmission_risks(model), recorder
    )
    EpiBranch.apply_observation!(observation, state, rng)
    return state
end

# A route that forwards to a real `MassAction` and records every infector it
# is asked to propose along, as a tracing wrapper does (`_TracedProposals` in
# EpiBranch's network code, `src/networks/`), to check that a resumed redraw (`EpiBranch.resume_route!`) is
# submitted through the wrapper rather than the `MassAction` underneath.
struct _RecordingMassAction
    inner::EpiBranch.MassAction
    proposed::Dict{Int, Vector{Int}}
end
_RecordingMassAction(inner) = _RecordingMassAction(inner, Dict{Int, Vector{Int}}())
(r::_RecordingMassAction)(infector_id, state) = r.inner(infector_id, state)
EpiBranch.proposes_own_contacts(::_RecordingMassAction) = true
EpiBranch.route_pair_kernel(r::_RecordingMassAction, infector_id, target_id, state) =
    EpiBranch.route_pair_kernel(r.inner, infector_id, target_id, state)
function EpiBranch.propose_along(
        r::_RecordingMassAction, infector_id, state, open_t, close_t, capped, traits
    )
    contacts = collect(
        EpiBranch.propose_along(r.inner, infector_id, state, open_t, close_t, capped, traits)
    )
    append!(get!(r.proposed, infector_id, Int[]), (id for (id, _) in contacts))
    return contacts
end
EpiBranch.pending_beyond(r::_RecordingMassAction, state, reinfects::Bool) =
    EpiBranch.pending_beyond(r.inner, state, reinfects)
EpiBranch.resumable_route(r::_RecordingMassAction) = EpiBranch.resumable_route(r.inner)
EpiBranch.resume_route!(r::_RecordingMassAction, race, ri, old_max_time, traits) =
    EpiBranch.resume_route!(r.inner, race, ri, old_max_time, traits, r)

# A self-proposing route over a ring of `n` people: each infector contacts its
# two neighbours at exponential times.
struct _RingProposer
    n::Int
    rate::Float64
end
EpiBranch.proposes_own_contacts(::_RingProposer) = true
EpiBranch.route_pair_kernel(r::_RingProposer, infector_id, target_id, state) =
    Exponential(inv(r.rate))
function EpiBranch.propose_along(
        r::_RingProposer, infector_id, state, open_t, close_t, capped, traits
    )
    return [
        (mod1(infector_id + d, r.n), open_t + rand(state.rng, Exponential(inv(r.rate))))
            for d in (-1, 1)
    ]
end
EpiBranch.pending_beyond(::_RingProposer, state, reinfects::Bool) = false

# A homogeneous population whose infectious window never closes (`until =
# ()`), raced over a `_RecordingMassAction`; `route` is filled in with the
# instance `simulate_once` built, so a test can inspect what it recorded.
struct RecordingHomogeneous <: EpiBranch.TransmissionModel
    population_size::Int
    transmission_rate::Float64
    route::Base.RefValue{Union{Nothing, _RecordingMassAction}}
end
RecordingHomogeneous(population_size, transmission_rate) =
    RecordingHomogeneous(
    population_size, transmission_rate,
    Base.RefValue{Union{Nothing, _RecordingMassAction}}(nothing)
)
EpiBranch.population_size(m::RecordingHomogeneous) = m.population_size
function EpiBranch.simulate_once(
        model::RecordingHomogeneous, sim_opts::EpiBranch.SimOpts;
        interventions, attributes, progression, observation, recorder, rng
    )
    N = model.population_size
    β = model.transmission_rate
    state = EpiBranch.new_state(model, progression, attributes, rng)
    EpiBranch.add_individuals!(state, N, interventions)
    members = collect(1:N)
    route = _RecordingMassAction(EpiBranch.MassAction(state, members; rate = (_, _) -> β / N))
    model.route[] = route
    EpiBranch.sellke_race!(
        state, members, rng, sim_opts;
        seeding = EpiBranch.RaceSeeding((best, _, _) -> (best[1:(sim_opts.n_initial)] .= 0)),
        routes = (
            EpiBranch.RaceRoute(
                route; from = EpiBranch.infectious_from(progression), until = ()
            ),
        ),
        interventions,
        risks = EpiBranch.transmission_risks(model), recorder
    )
    EpiBranch.apply_observation!(observation, state, rng)
    return state
end

@testset "simulate(model, state; max_time) continuation" begin
    @testset "continuing a closing window agrees bit for bit with one run" begin
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.4, population_size = 2000);
            progression = [Transition(:recovered; rate = 0.2, terminal = true)]
        )
        state = simulate(model; max_time = 5.0, n_initial = 5, rng = StableRNG(1))
        @test !state.extinct
        continued = simulate(model, state; max_time = 30.0)
        direct = simulate(model; max_time = 30.0, n_initial = 5, rng = StableRNG(1))
        @test continued === state
        @test continued.cumulative_cases == direct.cumulative_cases
        @test all(
            isequal(a.infection_time, b.infection_time) for
                (a, b) in zip(individuals(continued), individuals(direct))
        )
    end

    @testset "a continued run names no route where the first call named none" begin
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.4, population_size = 200);
            progression = [Transition(:recovered; rate = 0.2, terminal = true)]
        )
        state = simulate(model; max_time = 2.0, n_initial = 5, rng = StableRNG(1))
        n_before = state.cumulative_cases
        continued = simulate(model, state; max_time = 30.0)
        @test continued.cumulative_cases > n_before
        @test !any(haskey(ind.state, :infection_route) for ind in individuals(continued))
    end

    @testset "a resumed race refuses a seeding of its own" begin
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.4, population_size = 200);
            progression = [Transition(:recovered; rate = 0.2, terminal = true)]
        )
        state = simulate(model; max_time = 2.0, n_initial = 5, rng = StableRNG(1))
        paused = state.continuation
        @test_throws ArgumentError EpiBranch._sellke_race!(
            state, paused.members, StableRNG(1); routes = paused.routes,
            seeding = EpiBranch.RaceSeeding((best, _, _) -> nothing),
            max_time = 5.0, resume = paused
        )
    end

    @testset "chained continuations agree with one run straight through" begin
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.4, population_size = 2000);
            progression = [Transition(:recovered; rate = 0.2, terminal = true)]
        )
        chained = simulate(model; max_time = 5.0, n_initial = 5, rng = StableRNG(7))
        chained = simulate(model, chained; max_time = 15.0)
        chained = simulate(model, chained; max_time = 30.0)
        direct = simulate(model; max_time = 30.0, n_initial = 5, rng = StableRNG(7))
        @test chained.cumulative_cases == direct.cumulative_cases
        @test all(
            isequal(a.infection_time, b.infection_time) for
                (a, b) in zip(individuals(chained), individuals(direct))
        )
    end

    @testset "a bare process continues the same way" begin
        # No progression at all, so (as for the never-closing window below)
        # mass action never finishes sampling a window in one call; agreement
        # is in distribution rather than bit for bit.
        process = HomogeneousProcess(transmission_rate = 0.4, population_size = 1500)
        final_size(seed; split) = begin
            if split === nothing
                simulate(process; max_time = 15.0, n_initial = 5, rng = StableRNG(seed)).cumulative_cases
            else
                state = simulate(process; max_time = split, n_initial = 5, rng = StableRNG(seed))
                simulate(process, state; max_time = 15.0).cumulative_cases
            end
        end
        direct = [final_size(s; split = nothing) for s in 1:150]
        continued = [final_size(s; split = 3.0) for s in 1:150]
        @test isapprox(mean(direct), mean(continued); rtol = 0.1)
    end

    @testset "mass action with a window that never closes agrees in distribution" begin
        # No `until` ever reached: the infectious window never closes, so
        # mass action samples contacts only up to the race's time limit and
        # must redraw the cut pairs on continuation.
        process = HomogeneousProcess(transmission_rate = 0.3, population_size = 1500)
        final_size(seed; split) = begin
            if split === nothing
                simulate(process; max_time = 20.0, n_initial = 5, rng = StableRNG(seed)).cumulative_cases
            else
                state = simulate(process; max_time = split, n_initial = 5, rng = StableRNG(seed))
                simulate(process, state; max_time = 20.0).cumulative_cases
            end
        end
        direct = [final_size(s; split = nothing) for s in 1:150]
        continued = [final_size(s; split = 4.0) for s in 1:150]
        @test isapprox(mean(direct), mean(continued); rtol = 0.1)
    end

    @testset "a resumed redraw is submitted through a wrapper around mass action" begin
        # A wrapper that records every infector it is asked to propose along,
        # as the tracing wrapper in EpiBranch's network code (`src/networks/`) does, must still see the
        # pairs a continuation redraws once the race resumes with a later
        # time limit: otherwise the redraw lands on the `MassAction`
        # underneath, and its record goes stale from the first `simulate`
        # call on.
        model = ModelSpec(RecordingHomogeneous(300, 0.6))
        state = simulate(model; max_time = 3.0, n_initial = 5, rng = StableRNG(2))
        route = model.process.route[]
        @test EpiBranch.route_pair_kernel(route, 1, 2, state) ==
            EpiBranch.route_pair_kernel(route.inner, 1, 2, state)
        before = deepcopy(route.proposed)
        @test !isempty(before)
        simulate(model, state; max_time = 20.0)
        @test any(
            length(get(route.proposed, infector, Int[])) > length(contacts)
                for (infector, contacts) in before
        )
    end

    @testset "a branching process continues the same way" begin
        model = ModelSpec(BranchingProcess(NegBin(3.0, 0.15), Gamma(2.5, 2.0)))
        state = simulate(model; max_time = 5.0, max_cases = 10_000, rng = StableRNG(6))
        continued = simulate(model, state; max_time = 20.0)
        direct = simulate(model; max_time = 20.0, max_cases = 10_000, rng = StableRNG(6))
        @test length(individuals(continued)) == length(individuals(direct))
        @test continued.cumulative_cases == direct.cumulative_cases
        @test all(
            isequal(a.infection_time, b.infection_time) for
                (a, b) in zip(individuals(continued), individuals(direct))
        )
    end

    @testset "continuing a cut race agrees on uninfected contacts with risks" begin
        # Isolation gives the race a risk that can block a proposal, and
        # `clinical_presentation` closes each case's window at onset: between
        # them, some contacts are undecided when `max_time` cuts the race, and
        # some are born after their infector's window closed. Both groups must
        # keep the time a straight run keeps, not the `NaN` that a race only
        # cut for continuation would write too soon.
        model = ModelSpec(
            BranchingProcess(NegBin(3, 0.5), Gamma(2.5, 2));
            attributes = clinical_presentation(incubation_period = Gamma(5, 1)),
            interventions = [
                Isolation(delay = Dirac(0.5), duration = Inf),
            ]
        )
        for seed in (4, 5, 7, 12)
            state = simulate(model; max_time = 5.0, max_cases = 10_000, rng = StableRNG(seed))
            continued = simulate(model, state; max_time = 20.0)
            direct = simulate(
                model; max_time = 20.0, max_cases = 10_000, rng = StableRNG(seed)
            )
            @test continued.cumulative_cases == direct.cumulative_cases
            @test all(
                isequal(a.infection_time, b.infection_time) for
                    (a, b) in zip(individuals(continued), individuals(direct))
            )
        end
    end

    @testset "continuing a state that already reached extinction is a no-op" begin
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.4, population_size = 20);
            progression = [Transition(:recovered; rate = 5.0, terminal = true)]
        )
        state = simulate(model; max_time = 50.0, rng = StableRNG(3))
        @test state.extinct
        continued = simulate(model, state; max_time = 100.0)
        @test continued === state
    end

    @testset "a stop by a stopping rule or max_generation is not continued" begin
        # `MaxCases` settles its triggering case before it stops the race. The
        # leftover queue still has further events pending; popping them would
        # let more cases through the cap. Resuming such a state must leave it
        # alone, not pop its queue further.
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 2.0, population_size = 500);
            progression = sir(1.0)
        )
        capped_cases = simulate(
            model; n_initial = 3,
            stopping_rules = [Extinction(), MaxCases(5)], rng = StableRNG(4)
        )
        @test capped_cases.cumulative_cases == 5
        @test !is_extinct(capped_cases)
        continued_cases = simulate(model, capped_cases; max_time = 1000.0)
        @test continued_cases === capped_cases
        @test continued_cases.cumulative_cases == 5

        capped_generations = simulate(
            model; n_initial = 3,
            stopping_rules = [Extinction(), MaxGenerations(3)], rng = StableRNG(4)
        )
        @test !is_extinct(capped_generations)
        before = capped_generations.cumulative_cases
        continued_generations = simulate(model, capped_generations; max_time = 1000.0)
        @test continued_generations === capped_generations
        @test continued_generations.cumulative_cases == before
    end

    @testset "a stopping-rule or max_generation stop still returns buffers to the pool" begin
        # A continuation built for such a stop can never be resumed (see
        # above). Keeping it would withhold its buffers from the task-local
        # pool forever, instead of returning them as an extinct run does.
        # Each check runs in its own task for a pool of its own.
        pool_size(T) = begin
            pool = get(task_local_storage(), T, nothing)
            pool === nothing ? 0 : length(pool)
        end
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 2.0, population_size = 500);
            progression = sir(1.0)
        )
        extinct_buffers = fetch(
            Threads.@spawn begin
                state = simulate(model; n_initial = 3, rng = StableRNG(4))
                @assert is_extinct(state)
                pool_size(EpiBranch._RaceBuffers{Float64})
            end
        )
        capped_buffers = fetch(
            Threads.@spawn begin
                state = simulate(
                    model; n_initial = 3,
                    stopping_rules = [Extinction(), MaxCases(5)], rng = StableRNG(4)
                )
                @assert !is_extinct(state)
                pool_size(EpiBranch._RaceBuffers{Float64})
            end
        )
        @test capped_buffers == extinct_buffers

        branching_model = ModelSpec(BranchingProcess(NegBin(3.0, 0.15), Gamma(2.5, 2.0)))
        extinct_tree = fetch(
            Threads.@spawn begin
                state = simulate(
                    branching_model;
                    stopping_rules = [Extinction(), MaxCases(5)], rng = StableRNG(1)
                )
                @assert is_extinct(state)
                pool_size(EpiBranch._Tree{Float64})
            end
        )
        capped_tree = fetch(
            Threads.@spawn begin
                state = simulate(
                    branching_model;
                    stopping_rules = [Extinction(), MaxCases(5)], rng = StableRNG(3)
                )
                @assert !is_extinct(state)
                pool_size(EpiBranch._Tree{Float64})
            end
        )
        @test capped_tree == extinct_tree
    end

    @testset "max_time must move past the state's own" begin
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.4, population_size = 500);
            progression = [Transition(:recovered; rate = 0.2, terminal = true)]
        )
        state = simulate(model; max_time = 5.0, n_initial = 5, rng = StableRNG(4))
        @test !state.extinct
        @test_throws ArgumentError simulate(model, state; max_time = 5.0)
        @test_throws ArgumentError simulate(model, state; max_time = 2.0)
    end

    @testset "a continuation takes interventions the first call lacked" begin
        n = 4000
        spec(ivs = []) = ModelSpec(
            MixingProcess(; population = Population(n), rate = (a, b) -> 0.4 / n);
            progression = [
                Transition(:recovered; from = :infection, delay = Exponential(5.0), terminal = true),
            ],
            interventions = ivs
        )
        infected(s) = count(is_infected, individuals(s))
        campaign = MassVaccination(
            eligibility_time = (rng, ind) -> 20.0, all_or_nothing_efficacy = 1.0,
            leaky_efficacy = 1.0
        )
        paused = simulate(spec(); n_initial = 20, max_time = 20.0, rng = StableRNG(1))
        at_pause = infected(paused)
        plain = simulate(spec(), deepcopy(paused); max_time = 60.0)
        @test infected(plain) > at_pause + 100

        # Everyone is fully protected from the pause on. No later contact
        # transmits, and contacts before the pause stand.
        vaccinated = simulate(spec([campaign]), paused; max_time = 60.0)
        @test infected(vaccinated) == at_pause

        # A dose to which only 90% respond, added at the pause, slows the outbreak.
        paused = simulate(spec(); n_initial = 20, max_time = 20.0, rng = StableRNG(1))
        leaky = MassVaccination(
            eligibility_time = (rng, ind) -> 20.0, all_or_nothing_efficacy = 0.9,
            leaky_efficacy = 1.0
        )
        slowed = simulate(spec([leaky]), paused; max_time = 60.0)
        @test at_pause < infected(slowed) < infected(plain)
    end

    @testset "a continuation keeps the response already drawn for a dose" begin
        n = 4000
        spec(ivs) = ModelSpec(
            MixingProcess(; population = Population(n), rate = (a, b) -> 0.4 / n);
            progression = [
                Transition(:recovered; from = :infection, delay = Exponential(5.0), terminal = true),
            ],
            interventions = ivs
        )
        dose(; kw...) = MassVaccination(
            eligibility_time = 0, all_or_nothing_efficacy = 0.5, leaky_efficacy = 0.8; kw...
        )
        paused = simulate(spec([dose()]); n_initial = 20, max_time = 10.0, rng = StableRNG(1))
        before = [vaccine_efficacy(i) for i in individuals(paused)]
        @test 0.45 < count(==(0.8), before) / length(before) < 0.55
        # The same dose with a changed coverage: whoever responded still does,
        # and the share of responders among the vaccinated stays at one half.
        continued = simulate(spec([dose(coverage = 0.9)]), paused; max_time = 20.0)
        after = [vaccine_efficacy(i) for i in individuals(continued)]
        @test after[1:length(before)] == before
        vaccinated = filter(i -> is_vaccinated(i), individuals(continued))
        share = count(i -> vaccine_efficacy(i) > 0, vaccinated) / length(vaccinated)
        @test 0.45 < share < 0.55
    end

    @testset "a continued run with listed contacts takes a blocking intervention" begin
        # Listed targets (households, networks) have one drawn contact time per
        # pair. A contact not yet made at the pause is redrawn from its kernel
        # conditional on falling after the elapsed time, so a non-memoryless
        # kernel agrees with a run that had the intervention from the pause.
        sir = [Transition(:recovered; from = :infection, delay = 5.0, terminal = true)]
        campaign = MassVaccination(
            eligibility_time = (rng, ind) -> 4.0, all_or_nothing_efficacy = 0.8,
            leaky_efficacy = 1.0
        )
        infected(s) = count(is_infected, individuals(s))
        function agree(process, seeds)
            spec(ivs) = ModelSpec(process; progression = sir, interventions = ivs)
            reps = 400
            continued = map(1:reps) do i
                paused = simulate(
                    spec([]); seeds..., max_time = 4.0, rng = StableRNG(i)
                )
                infected(simulate(spec([campaign]), paused; max_time = 60.0))
            end
            straight = map(1:reps) do i
                infected(
                    simulate(
                        spec([campaign]); seeds..., max_time = 60.0, rng = StableRNG(10_000 + i)
                    )
                )
            end
            plain = map(1:reps) do i
                infected(
                    simulate(spec([]); seeds..., max_time = 60.0, rng = StableRNG(20_000 + i))
                )
            end
            se = sqrt(var(continued) / reps + var(straight) / reps)
            return mean(continued), mean(straight), mean(plain), se
        end
        for (process, seeds) in (
                (HouseholdProcess(fill(5, 80), Gamma(3.0, 1.5); introductions = IntroductionHazard(rate = 0.0, until = 100.0)), (;)),
                (
                    NetworkProcess(
                        [[mod1(i + d, 300) for d in vcat(-3:-1, 1:3)] for i in 1:300],
                        Gamma(3.0, 1.5)
                    ), (; n_initial = 10),
                ),
            )
            c, s, p, se = agree(process, seeds)
            @test abs(c - s) < 4 * se
            @test c < p - 4 * se
        end
    end

    @testset "a continuation whose route cannot resume is refused" begin
        # `_UnresumableMassAction` reports a pending window just as mass
        # action does, but has no `resume_route!` to redraw it: the run that
        # would otherwise need continuing is refused up front, rather than
        # silently dropping those contacts on a later `simulate(model, state;
        # max_time)` call.
        model = ModelSpec(NoResumeHomogeneous(500, 2.0))
        @test_throws ArgumentError simulate(
            model; max_time = 0.01, n_initial = 3, rng = StableRNG(1)
        )
    end

    @testset "no observation on continuation" begin
        counter = CountingObservation()
        model = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.4, population_size = 500);
            progression = [Transition(:recovered; rate = 0.2, terminal = true)],
            observation = counter
        )
        state = simulate(model; max_time = 5.0, n_initial = 5, rng = StableRNG(5))
        @test !state.extinct
        @test counter.counter[1] == 1
        simulate(model, state; max_time = 30.0)
        @test counter.counter[1] == 1
    end
end

# Mutable, so a deep copy of it is a different object.
mutable struct CountingProbe <: EpiBranch.AbstractIntervention
    seen::Int
end
EpiBranch.needs_contacts(::CountingProbe) = false
EpiBranch.initialise_individual!(p::CountingProbe, individual, state) = (p.seen += 1; nothing)

@testset "copy(state)" begin
    model = ModelSpec(
        HomogeneousProcess(transmission_rate = 0.4, population_size = 2000);
        progression = [Transition(:recovered; rate = 0.2, terminal = true)]
    )
    start() = simulate(model; max_time = 5.0, n_initial = 5, rng = StableRNG(11))
    times(s) = [ind.infection_time for ind in individuals(s)]
    same(a, b) = a.cumulative_cases == b.cumulative_cases &&
        length(individuals(a)) == length(individuals(b)) &&
        all(isequal(x, y) for (x, y) in zip(times(a), times(b)))

    @testset "pending actions affect only the continued population" begin
        action_model = ModelSpec(
            HomogeneousProcess(transmission_rate = 0.4, population_size = 500);
            progression = [Transition(:recovered; rate = 0.2, terminal = true)],
            interventions = [ContinuationAction()]
        )
        for original_first in (false, true)
            state = simulate(action_model; max_time = 5.0, n_initial = 5, rng = StableRNG(11))
            @test !isempty(state.continuation.buffers.pending_actions)
            deep = deepcopy(state)
            copied = copy(state)
            first, second = original_first ? (state, copied) : (copied, state)
            simulate(action_model, first; max_time = 12.0)
            @test get(individuals(first)[1].state, :continued_action, nothing) == 10.0
            @test !haskey(individuals(second)[1].state, :continued_action)
            simulate(action_model, second; max_time = 12.0)
            simulate(action_model, deep; max_time = 12.0)
            @test get(individuals(second)[1].state, :continued_action, nothing) == 10.0
            @test get(individuals(deep)[1].state, :continued_action, nothing) == 10.0
            @test same(state, deep)
            @test same(copied, deep)
        end
    end

    @testset "continuing a copy agrees with continuing a deepcopy" begin
        state = start()
        deep = deepcopy(state)
        shallow = copy(state)
        simulate(model, deep; max_time = 30.0)
        simulate(model, shallow; max_time = 30.0)
        @test shallow.cumulative_cases > state.cumulative_cases
        @test same(shallow, deep)
        # Continuing the original after copying also gives the same result
        # as continuing its deepcopy.
        simulate(model, state; max_time = 30.0)
        @test same(state, deep)
    end

    @testset "a copied continuation shares its interventions and copies its buffers" begin
        # A plain deep copy would duplicate the probe and the mixture kernel.
        adjacency = [[mod1(i - 1, 300), mod1(i + 1, 300)] for i in 1:300]
        probe = CountingProbe(0)
        probed = ModelSpec(
            NetworkProcess(
                adjacency, MixtureModel([Exponential(5.0), Exponential(2.0)], [0.5, 0.5]);
                until = (:recovered,)
            );
            progression = [
                Transition(:infectious; from = :infection, delay = Gamma(2, 3)),
                Transition(:recovered; from = :infectious, delay = Gamma(2, 6), terminal = true),
            ],
            interventions = [probe]
        )
        state = simulate(probed; n_initial = 2, max_time = 10.0, rng = StableRNG(3))
        c = state.continuation
        @test deepcopy(c.interventions)[1] !== probe
        @test deepcopy(c.transmission) !== c.transmission
        d = deepcopy(c)
        @test d.interventions[1] === probe
        @test d.transmission === c.transmission
        @test d.buffers !== c.buffers
        for name in (:best, :processed, :represents, :head, :openings, :proposals, :pending_actions)
            @test getfield(d.buffers, name) !== getfield(c.buffers, name)
            @test isequal(getfield(d.buffers, name), getfield(c.buffers, name))
        end
    end

    @testset "a copy of a network run shares the contact network" begin
        adjacency = [[mod1(i - 1, 300), mod1(i + 1, 300)] for i in 1:300]
        net = ModelSpec(
            NetworkProcess(adjacency, Exponential(5.0); until = (:recovered,));
            progression = [
                Transition(:infectious; from = :infection, delay = Gamma(2, 3)),
                Transition(:recovered; from = :infectious, delay = Gamma(2, 6), terminal = true),
            ]
        )
        state = simulate(net; n_initial = 2, max_time = 10.0, rng = StableRNG(3))
        copied = copy(state)
        deep = deepcopy(state)
        @test copied.continuation.contacts === state.continuation.contacts
        @test copied.continuation.routes[1].targets === state.continuation.routes[1].targets
        @test copied.continuation.routes[1].window.reach === state.continuation.routes[1].window.reach
        simulate(net, copied; max_time = 40.0)
        simulate(net, deep; max_time = 40.0)
        @test copied.cumulative_cases > state.cumulative_cases
        @test same(copied, deep)
    end

    @testset "a copy of a routed network run keeps a self-proposing route's tracing state" begin
        route = _RingProposer(200, 0.3)
        ring = ModelSpec(
            RoutedNetwork([RouteWindow(:ring; kernel = nothing, reach = route)]; n = 200);
            progression = [
                Transition(:infectious; from = :infection, delay = Gamma(2, 3)),
                Transition(:recovered; from = :infectious, delay = Gamma(2, 6), terminal = true),
            ],
            interventions = [
                ContactTracing(TraceEveryone(), 1.0, Dirac(0.5), Quarantine(duration = 5.0)),
            ]
        )
        state = simulate(ring; n_initial = 2, max_time = 10.0, rng = StableRNG(5))
        copied = copy(state)
        deep = deepcopy(state)
        @test copied.continuation.contacts !== state.continuation.contacts
        simulate(ring, copied; max_time = 40.0)
        simulate(ring, deep; max_time = 40.0)
        simulate(ring, state; max_time = 40.0)
        @test copied.cumulative_cases > 2
        @test same(copied, deep)
        @test same(state, deep)
    end

    @testset "common random numbers retain independent substreams" begin
        state = simulate(model; max_time = 5.0, n_initial = 5, rng = CommonRandomNumbers(11))
        rand(EpiBranch.stream(state.rng, 1, :contact))
        deep = deepcopy(state)
        copied = copy(state)
        @test copied.rng.rng !== state.rng.rng
        @test copied.rng.substreams !== state.rng.substreams
        @test EpiBranch.stream(copied.rng, 1, :contact) !==
            EpiBranch.stream(state.rng, 1, :contact)
        for s in (copied, state, deep)
            simulate(model, s; max_time = 30.0)
        end
        @test same(copied, deep)
        @test same(state, deep)
        @test rand(copied.rng) == rand(state.rng) == rand(deep.rng)
        @test rand(EpiBranch.stream(copied.rng, 1, :contact)) ==
            rand(EpiBranch.stream(state.rng, 1, :contact)) ==
            rand(EpiBranch.stream(deep.rng, 1, :contact))
    end

    @testset "a copy shares people until one side looks at them" begin
        state = start()
        copied = copy(state)
        n = length(individuals(state))
        @test n == length(individuals(copied))
        @test individuals(state).people[3] === individuals(copied).people[3]
        @test individuals(copied)[3] !== individuals(state)[3]
        @test isequal(
            individuals(copied)[3].infection_time,
            individuals(state)[3].infection_time
        )
        @test individuals(state).people[4] === individuals(copied).people[4]
        @test copied.rng !== state.rng
        @test copied.active_ids !== state.active_ids
    end

    @testset "continuing a copy and counting from it leaves most people shared" begin
        state = start()
        copied = copy(state)
        simulate(model, copied; max_time = 6.0)
        owned = count(individuals(copied).owned)
        @test owned < length(individuals(copied)) ÷ 10
        TransitionCount(:infection)(copied, (5.0, 6.0))
        Prevalence(:infection, :recovered)(copied, (5.0, 6.0))
        @test count(individuals(copied).owned) == owned
    end

    @testset "a copy continues with interventions that hold vectors as the original does" begin
        isolating = ModelSpec(
            HomogeneousProcess(transmission_rate = 1.5, population_size = 2000);
            progression = [Transition(:recovered; rate = 0.2, terminal = true)],
            interventions = [
                Isolation(
                    delay = DiscreteNonParametric([0.5, 1.0, 2.0], [0.3, 0.4, 0.3]),
                    duration = Inf
                ),
            ]
        )
        state = simulate(isolating; max_time = 5.0, n_initial = 30, rng = StableRNG(11))
        deep = deepcopy(state)
        copied = copy(state)
        for s in (deep, copied, state)
            simulate(isolating, s; max_time = 6.0)
        end
        @test count(individuals(copied).owned) < length(individuals(copied)) ÷ 2
        @test same(copied, state)
        @test same(deep, state)
    end

    @testset "a copy keeps the groups GroupVaccination has already triggered" begin
        grouped = ModelSpec(
            BranchingProcess(NegBin(2.0, 0.5), Gamma(3.0, 1.5));
            interventions = [
                Isolation(delay = 1.0, duration = Inf),
                GroupVaccination(
                    leaky_efficacy = 0.9, eligibility = OnSymptomOnset(),
                    dose_delay = DiscreteNonParametric([0.5, 1.0, 2.0], [0.3, 0.4, 0.3])
                ),
            ],
            attributes = [
                clinical_presentation(
                    incubation_period = Gamma(2.0, 1.0), prob_asymptomatic = 0.2
                ),
                (rng, ind) -> (ind.state[:group] = rand(rng, 1:20); nothing),
            ]
        )
        state = simulate(
            grouped; max_time = 6.0, n_initial = 10, max_cases = 3000, rng = StableRNG(1)
        )
        deep = deepcopy(state)
        copied = copy(state)
        for s in (deep, copied, state)
            simulate(grouped, s; max_time = 12.0)
        end
        @test same(copied, state)
        @test same(deep, state)
    end

    @testset "changing one copy leaves the other unchanged" begin
        state = start()
        before = times(state)
        cases = state.cumulative_cases
        copied = copy(state)
        simulate(model, copied; max_time = 30.0)
        individuals(copied)[1].state[:marker] = true
        @test isequal(times(state), before)
        @test state.cumulative_cases == cases
        @test !haskey(individuals(state)[1].state, :marker)
        individuals(state)[2].infection_time = -1.0
        @test individuals(copied)[2].infection_time != -1.0
    end

    @testset "copies of copies stay independent" begin
        state = start()
        a = copy(state)
        b = copy(a)
        individuals(a)[1].state[:marker] = :a
        individuals(b)[1].state[:marker] = :b
        @test !haskey(individuals(state)[1].state, :marker)
        @test individuals(a)[1].state[:marker] == :a
        @test individuals(b)[1].state[:marker] == :b
    end

    @testset "appending to a copy does not grow the original" begin
        state = start()
        n = length(individuals(state))
        copied = copy(state)
        push!(individuals(copied), individuals(copied)[1])
        @test length(individuals(state)) == n
        @test length(individuals(copied)) == n + 1
    end
end

@testset "shared people vector" begin
    model = ModelSpec(
        HomogeneousProcess(transmission_rate = 0.4, population_size = 500);
        progression = [Transition(:recovered; rate = 0.2, terminal = true)]
    )
    state = simulate(model; max_time = 5.0, n_initial = 5, rng = StableRNG(11))
    copied = copy(state)
    people = individuals(copied)
    n = length(people)

    @testset "setindex! takes ownership of the replacement" begin
        replacement = Individual(; id = 1, infection_time = -2.0)
        people[1] = replacement
        @test people[1] === replacement
        @test individuals(state)[1] !== replacement
    end

    @testset "resize! grows and shrinks both vectors together" begin
        resize!(people, n + 2)
        @test length(people) == n + 2
        @test length(people.owned) == n + 2
        @test all(people.owned[(n + 1):(n + 2)])
        resize!(people, n - 1)
        @test length(people) == n - 1
        @test length(individuals(state)) == n
    end
end

@testset "A continuation uses the transmission of the model it is given" begin
    function ring(n, k)
        return [unique([mod1(i + d, n) for d in vcat(-k:-1, 1:k)]) for i in 1:n]
    end
    adjacency = [unique(vcat(a, [mod1(i * 7 + 3, 600)])) for (i, a) in enumerate(ring(600, 3))]
    adjacency = [filter(!=(i), a) for (i, a) in enumerate(adjacency)]
    function net_model(multiplier, ivs)
        return ModelSpec(
            NetworkProcess(
                adjacency,
                PairKernel(
                    ctx -> Exponential(1 / 0.08); calendar = Steps([20.0], [1.0, multiplier])
                );
                until = (:recovered,)
            );
            interventions = ivs,
            progression = [
                Transition(:infectious; from = :infection, delay = Gamma(2, 3)),
                Transition(:recovered; from = :infectious, delay = Gamma(2, 6), terminal = true),
            ]
        )
    end
    infected(state) = count(is_infected, state.individuals)
    runs = 150
    # With no intervention the race keeps no proposal lists, with a blocking one it does.
    for ivs in (AbstractIntervention[], [Isolation(delay = Exponential(2.0), duration = Inf)])
        single = [
            infected(simulate(net_model(0.2, ivs); n_initial = 5, max_time = 50.0, rng = StableRNG(r)))
                for r in 1:runs
        ]
        paused = map(1:runs) do r
            state = simulate(net_model(1.0, ivs); n_initial = 5, max_time = 20.0, rng = StableRNG(r))
            infected(simulate(net_model(0.2, ivs), state; max_time = 50.0, rng = StableRNG(1000 + r)))
        end
        unchanged = [
            infected(simulate(net_model(1.0, ivs); n_initial = 5, max_time = 50.0, rng = StableRNG(r)))
                for r in 1:runs
        ]
        @test mean(unchanged) > 1.5 * mean(single)
        @test abs(mean(paused) - mean(single)) < 0.2 * mean(single)
    end
end

@testset "Continuing with a rebuilt tracer keeps earlier traces" begin
    build() = ModelSpec(
        HomogeneousProcess(transmission_rate = 1.5, population_size = 40);
        attributes = clinical_presentation(incubation_period = 0.0),
        progression = [Transition(:recovered; from = :infection, delay = 6.0, terminal = true)],
        interventions = [
            ContactTracing(
                OnSymptomOnset(), 0.6, DiscreteNonParametric([0.1, 0.3], [0.5, 0.5]), FlagOnly()
            ),
        ]
    )
    for next_model in (identity, model -> build())
        model = build()
        state = simulate(model; n_initial = 3, max_time = 1.0, rng = StableRNG(1))
        simulate(next_model(model), state; max_time = 1.1)
        timed = filter(i -> isfinite(get(i.state, :trace_time, Inf)), individuals(state))
        @test !isempty(timed)
        @test all(is_traced, timed)
    end
end

@testset "Adding contact tracing to a mass-action run that kept no contacts is refused" begin
    build(ivs) = ModelSpec(
        HomogeneousProcess(transmission_rate = 0.5, population_size = 60);
        attributes = clinical_presentation(incubation_period = 0.0),
        progression = [Transition(:recovered; from = :infection, delay = 6.0, terminal = true)],
        interventions = ivs
    )
    tracing = ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.1), FlagOnly(follow_up = 21.0))
    ring = RingVaccination(leaky_efficacy = 0.9)
    for added in (tracing, Scheduled(tracing; start_time = 1.0), ring)
        state = simulate(build([]); n_initial = 3, max_time = 1.0, rng = StableRNG(1))
        @test state.continuation !== nothing
        @test_throws "Scheduled" simulate(build([added]), state; max_time = 3.0)
        @test state.continuation.max_time == 1.0
    end
    # A run started with tracing, or one that adds an intervention reading no contacts, resumes.
    started = simulate(build([tracing]); n_initial = 3, max_time = 1.0, rng = StableRNG(1))
    @test simulate(build([tracing]), started; max_time = 2.0) === started
    plain = simulate(build([]); n_initial = 3, max_time = 1.0, rng = StableRNG(1))
    @test simulate(build([]), plain; max_time = 2.0) === plain
end
