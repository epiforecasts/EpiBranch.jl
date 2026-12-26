using Distributions
using Random
using StableRNGs
using Statistics

# A person with partial protection: a block no hazard can be listed for.
struct PartialBlock <: EpiBranch.AbstractIntervention end
EpiBranch.has_competing_risk(::PartialBlock) = true
EpiBranch.competing_risk(::PartialBlock, parent, contact, state) =
    Risk(block_probability = 0.5)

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

        # Ring vaccination would miss infections passed in themselves, so they are refused.
        ring = ModelSpec(
            HomogeneousProcess(transmission_rate = 1.5, population_size = 200);
            attributes = clinical_presentation(incubation_period = 2.0),
            progression = recover(6.0),
            interventions = [
                RingVaccination(
                    leaky_efficacy = 0.0, all_or_nothing_efficacy = 1.0, coverage = 1.0,
                    delay_to_immunity = 0.0
                ),
            ]
        )
        state = simulate(ring; max_time = 3.0, n_initial = 3, rng = StableRNG(1))
        infected = Set(ind.id for ind in individuals(state) if is_infected(ind))
        target = findfirst(ind -> !is_infected(ind), individuals(state))
        @test_throws "would miss these infections" continue_with_infections!(
            ring, state, [(id = target, time = 3.2, infector = first(infected))]; max_time = 3.4
        )
        @test Set(ind.id for ind in individuals(state) if is_infected(ind)) == infected
        @test state.continuation.max_time == 3.0
        # A step in which nobody was infected leaves nothing to trace.
        none = @NamedTuple{id::Int, time::Float64, infector::Int}[]
        continue_with_infections!(ring, state, none; max_time = 3.4)
        @test Set(ind.id for ind in individuals(state) if is_infected(ind)) == infected
        @test state.continuation.max_time == 3.4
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

    @testset "a contact is traced once a race reaches it" begin
        infected_ids(state) = Set(ind.id for ind in individuals(state) if is_infected(ind))
        function tracing(action; probability = 1.0, rate = 0.5, n = 40)
            return ModelSpec(
                HomogeneousProcess(transmission_rate = rate, population_size = n);
                attributes = clinical_presentation(incubation_period = 0.0),
                progression = recover(6.0),
                interventions = [
                    ContactTracing(OnSymptomOnset(), probability, Dirac(0.1), action),
                ]
            )
        end
        flagged = tracing(FlagOnly(follow_up = 21.0))
        traced_after(state, ids) = all(ids) do id
            person = individuals(state)[id]
            get(person.state, :trace_time, NaN) - person.infection_time ≈ 0.1
        end
        # A placed infection is traced from its own time, whatever contacts were
        # drawn for the same people before the pause.
        for seed in 1:60
            state = simulate(flagged; n_initial = 2, max_time = 1.0, rng = StableRNG(hash(seed)))
            before = infected_ids(state)
            given_state = copy(state)
            continue_with_infections!(
                flagged, state, Dict(:all => 4); max_time = 2.0, group = ind -> :all
            )
            placed = setdiff(infected_ids(state), before)
            @test length(placed) == 4
            @test traced_after(state, placed)

            infector = minimum(before)
            free = [id for id in 1:40 if id ∉ before]
            given = [(id = free[k], time = 1.0 + 0.2k, infector = infector) for k in 1:4]
            continue_with_infections!(flagged, given_state, given; max_time = 2.0)
            @test all(i -> individuals(given_state)[i.id].infection_time ≈ i.time, given)
            @test traced_after(given_state, [i.id for i in given])
        end
        # Nobody is traced by a case they had no contact with.
        quarantined = tracing(Quarantine(duration = Inf); rate = 0.6, n = 200)
        checked = 0
        for seed in 1:20
            state = simulate(
                quarantined; n_initial = 3, max_time = 1.0, rng = StableRNG(hash(seed))
            )
            continue_with_infections!(
                quarantined, state, Dict(:all => 4); max_time = 2.0, group = ind -> :all
            )
            simulate(quarantined, state; max_time = 5.0)
            # A run that has ended keeps no record of its contacts.
            state.continuation === nothing && continue
            checked += 1
            kept = state.continuation.rts[1][2].kept
            @test all(individuals(state)) do person
                all(get(person.state, :tracers, Int[])) do tracer
                    any(c -> c[1] == person.id && c[2] <= 5.0, get(kept, tracer, ()))
                end
            end
        end
        @test checked >= 10
        # A paused run traces the same people at the same times as one that never paused.
        function outcome(state)
            return [
                (
                    is_infected(person), person.infection_time,
                    get(person.state, :trace_time, nothing),
                    sort(get(person.state, :tracers, Int[])),
                ) for person in individuals(state)
            ]
        end
        for action in (FlagOnly(follow_up = 21.0), Quarantine(duration = 14.0))
            half = tracing(action; probability = 0.5)
            for seed in 1:10
                whole = simulate(
                    half; n_initial = 2, max_time = 7.0, rng = CommonRandomNumbers(seed)
                )
                state = simulate(
                    half; n_initial = 2, max_time = 2.0, rng = CommonRandomNumbers(seed)
                )
                @test all(individuals(state)) do person
                    get(person.state, :trace_time, -Inf) <= 2.1
                end
                # A copy keeps its own contacts still to be reached.
                branch = copy(state)
                simulate(half, state; max_time = 7.0)
                @test isequal(outcome(state), outcome(whole))
                simulate(half, branch; max_time = 7.0)
                @test isequal(outcome(branch), outcome(whole))
            end
        end
        # So does one with a random trace delay, quarantine or follow-up, and one
        # whose outbreak has ended by the pause with contacts still to trace.
        symptomatic = OnSymptomOnset()
        tracers = (
            ContactTracing(
                symptomatic, 0.7, Exponential(1.0), Quarantine(duration = Gamma(4.0, 2.0))
            ),
            ContactTracing(
                symptomatic, 0.7, Exponential(1.0),
                FlagOnly(probability = 0.6, delay = Exponential(1.0), follow_up = 21.0)
            ),
            ContactTracing(
                probability = 0.7, delay = 1.0, action = Quarantine(duration = 14.0)
            ),
        )
        ended = 0
        for tracer in tracers
            isolating = ModelSpec(
                HomogeneousProcess(transmission_rate = 0.5, population_size = 200);
                attributes = clinical_presentation(incubation_period = 1.0),
                progression = recover(6.0),
                interventions = [tracer, Isolation(delay = 1.0, duration = Inf)]
            )
            for seed in 1:20
                whole = simulate(
                    isolating; n_initial = 3, max_time = 8.0, rng = CommonRandomNumbers(seed)
                )
                state = simulate(
                    isolating; n_initial = 3, max_time = 3.0, rng = CommonRandomNumbers(seed)
                )
                ended += state.extinct
                simulate(isolating, state; max_time = 8.0)
                @test isequal(outcome(state), outcome(whole))
                @test state.extinct == whole.extinct
            end
        end
        @test ended > 0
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
