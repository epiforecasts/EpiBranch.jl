using Distributions
using StableRNGs

# Triggers the doses of a group at a fixed calendar day.
struct _PerGroupEligibleAt <: EpiBranch.TraceEligibility
    time::Float64
end
EpiBranch.trigger_time(e::_PerGroupEligibleAt, infector, state) = e.time

const _PG_MATRIX = [1.2 0.3; 0.3 1.2]
const _PG_NAMES = ["under5", "over5"]

_pg_gv(key; eligibility = _PerGroupEligibleAt(30.0)) = GroupVaccination(;
    leaky_efficacy = 0.9, group_key = key, eligibility
)

# Individual-based simulation over a population of types.
function _pg_types(budget; names = _PG_NAMES, kwargs...)
    spec = ModelSpec(
        BranchingProcess(
            _PG_MATRIX, R -> Poisson(R), Dirac(14.0);
            population = Population([30_000, 30_000]; groups = names)
        );
        attributes = clinical_presentation(
            incubation_period = Dirac(0.0), prob_asymptomatic = 0.0
        ),
        interventions = [CapacityConstrained(_pg_gv(:type); budget_per_period = budget, kwargs...)]
    )
    return simulate(
        spec; index_types = [fill(1, 120); fill(2, 120)], max_generations = 3,
        rng = StableRNG(1), max_cases = 10^5,
        stopping_rules = [Extinction(), MaxGenerations(3)]
    )
end

_pg_vaccinated(state, type) = count(
    ind -> is_vaccinated(ind) && individual_type(ind) == type, state.individuals
)

# A population of mixing groups, run by the individual-based simulation.
function _pg_mixing_spec(ivs; n = 2_000, names = _PG_NAMES)
    clinical = clinical_presentation(incubation_period = Dirac(0.0), prob_asymptomatic = 0.0)
    return ModelSpec(
        MixingProcess(;
            population = Population([n, n]; groups = names), mixing_by = (:age,),
            mixing = FrequencyDependent([0.5 0.1; 0.1 0.5])
        );
        progression = [Transition(:recovered; rate = 0.2, terminal = true)],
        attributes = clinical, interventions = ivs
    )
end

_pg_mixing_vaccinated(state, name) = count(
    ind -> is_vaccinated(ind) && ind.state[:age] == name, state.individuals
)

@testset "A budget per group" begin
    @testset "PerGroup is one specification" begin
        pg = PerGroup(:under5 => 10.0, "over5" => Steps([7.0], [0.0, 50.0]))
        @test pg.groups == ["under5", "over5"]
        @test PerGroup(Dict("a" => 1.0)).groups == ["a"]
        @test_throws ArgumentError PerGroup()
        @test_throws ArgumentError PerGroup(:a => 1.0, "a" => 2.0)
        @test_throws ArgumentError CapacityConstrained(
            _pg_gv(:type); budget_per_period = PerGroup(:a => -1.0)
        )
        # A schedule per group needs a finite period, as one for everyone does.
        @test_throws ArgumentError CapacityConstrained(
            _pg_gv(:type); budget_per_period = PerGroup(:a => Steps([1.0], [0.0, 1.0]))
        )
        @test_throws ArgumentError HeldCapacity(
            ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.0), Quarantine(duration = 5.0));
            capacity = PerGroup(:a => -1.0)
        )
    end

    @testset "individual-based simulation over types" begin
        state = _pg_types(PerGroup(:under5 => 40.0, :over5 => 70.0))
        @test _pg_vaccinated(state, 1) == 40
        @test _pg_vaccinated(state, 2) == 70
        # A group missing from the budget is an error.
        @test_throws ArgumentError _pg_types(PerGroup(:under5 => 40.0))
        # A name that is no group of the population is an error too.
        @test_throws ArgumentError _pg_types(
            PerGroup(:under5 => 40.0, :over5 => 70.0, :over50 => 1.0)
        )
        # Groups the population leaves unnamed are numbered from one.
        state = _pg_types(PerGroup(1 => 10.0, 2 => 20.0); names = NoTypeLabels())
        @test (_pg_vaccinated(state, 1), _pg_vaccinated(state, 2)) == (10, 20)
        # The usage of each group is read by its name.
        spec = ModelSpec(
            BranchingProcess(
                _PG_MATRIX, R -> Poisson(R), Dirac(14.0);
                population = Population([30_000, 30_000]; groups = _PG_NAMES)
            );
            attributes = clinical_presentation(
                incubation_period = Dirac(0.0), prob_asymptomatic = 0.0
            ),
            interventions = [
                CapacityConstrained(
                    _pg_gv(:type); budget_per_period = PerGroup(:under5 => 40.0, :over5 => 70.0)
                ),
            ]
        )
        state = simulate(
            spec; index_types = [fill(1, 120); fill(2, 120)], max_generations = 3,
            rng = StableRNG(1), max_cases = 10^5,
            stopping_rules = [Extinction(), MaxGenerations(3)]
        )
        cc = only(EpiBranch.interventions(spec))
        @test capacity_usage(cc, state, state.max_infection_time, :under5) == (used = 40, available = 40.0)
        @test capacity_usage(cc, state, state.max_infection_time, "over5") == (used = 70, available = 70.0)
    end

    @testset "a one-group PerGroup reports the doses of its group" begin
        cc = CapacityConstrained(
            MassVaccination(leaky_efficacy = 0.9, eligibility_time = 0.0);
            budget_per_period = PerGroup(:a => 5.0)
        )
        spec = ModelSpec(
            BranchingProcess(
                Poisson(1.5), Dirac(14.0); population = Population([1000]; groups = ["a"])
            );
            interventions = [cc],
            attributes = clinical_presentation(
                incubation_period = Dirac(0.0), prob_asymptomatic = 0.0
            )
        )
        state = simulate(
            spec; n_initial = 10, max_generations = 3, rng = StableRNG(1),
            stopping_rules = [Extinction(), MaxGenerations(3)]
        )
        @test capacity_usage(cc, state, state.max_infection_time, "a") ==
            (used = 5, available = 5.0)
    end

    @testset "a population without groups has none to name" begin
        spec = ModelSpec(
            BranchingProcess(Poisson(1.5), Dirac(14.0); population = Population(5_000));
            interventions = [
                CapacityConstrained(
                    _pg_gv(:g); budget_per_period = PerGroup(:a => 1.0)
                ),
            ],
            attributes = (rng, ind) -> (ind.state[:g] = 1)
        )
        @test_throws ArgumentError simulate(spec; n_initial = 5, max_generations = 3)
        err = try
            simulate(spec; n_initial = 5, max_generations = 3)
        catch e
            e
        end
        @test occursin("needs a population with groups", err.msg)
    end

    @testset "individual-based simulation over mixing groups" begin
        budget = PerGroup(:under5 => 40.0, :over5 => 70.0)
        iv = CapacityConstrained(
            _pg_gv(:age; eligibility = OnSymptomOnset()); budget_per_period = budget
        )
        state = simulate(
            _pg_mixing_spec([iv]); n_initial = 20, max_time = 30.0, rng = StableRNG(2)
        )
        @test _pg_mixing_vaccinated(state, "under5") == 40
        @test _pg_mixing_vaccinated(state, "over5") == 70
        @test_throws ArgumentError simulate(
            _pg_mixing_spec(
                [
                    CapacityConstrained(
                        _pg_gv(:age); budget_per_period = PerGroup(:under5 => 1.0)
                    ),
                ]
            ); n_initial = 20, max_time = 30.0, rng = StableRNG(2)
        )
    end

    @testset "HeldCapacity takes places per group" begin
        tracing = ContactTracing(
            TraceEveryone(), 1.0, Dirac(0.0), Quarantine(duration = 14.0)
        )
        spec(places) = ModelSpec(
            BranchingProcess(
                _PG_MATRIX, R -> Poisson(R), Dirac(5.0);
                population = Population([30_000, 30_000]; groups = _PG_NAMES)
            );
            attributes = clinical_presentation(
                incubation_period = Dirac(0.0), prob_asymptomatic = 0.0
            ),
            interventions = [HeldCapacity(tracing; capacity = places, hold = 14.0)]
        )
        run(places) = simulate(
            spec(places); index_types = [fill(1, 10); fill(2, 10)], max_generations = 3,
            rng = StableRNG(3), max_cases = 10^4
        )
        state = run(PerGroup(:under5 => 1, :over5 => 2))
        hc = only(EpiBranch.interventions(spec(PerGroup(:under5 => 1, :over5 => 2))))
        @test held_usage(hc, state, 0.0, :under5).capacity == 1
        @test held_usage(hc, state, 0.0, "over5").capacity == 2
        for t in 0.0:2.0:20.0
            @test held_usage(hc, state, t, :under5).held <= 1
            @test held_usage(hc, state, t, :over5).held <= 2
        end
        @test_throws ArgumentError run(PerGroup(:under5 => 1))
    end

    @testset "count-level simulation reads each type's own budget" begin
        spec(budget) = ModelSpec(
            BranchingProcess(
                _PG_MATRIX, R -> Poisson(R), DiscreteNonParametric([14], [1.0]);
                population = Population([40_000, 160_000]; groups = _PG_NAMES)
            );
            interventions = [
                CapacityConstrained(_pg_gv(:type); budget_per_period = budget),
            ]
        )
        rule = EpiBranch.count_rule(spec(PerGroup(:under5 => 100.0, :over5 => 30.0)))
        campaign = only(rule.campaigns)
        @test EpiBranch._doses_by_type(
            StableRNG(1), campaign, campaign.budget, 0.0, 14.0, [40_000, 160_000]
        ) == [100, 30]
        @test_throws ArgumentError EpiBranch.count_rule(spec(PerGroup(:under5 => 100.0)))
        @test_throws ArgumentError EpiBranch.count_rule(
            spec(PerGroup(:under5 => 100.0, :other => 30.0, :over5 => 1.0))
        )
    end
end

@testset "A budget per group read from an attribute" begin
    clinical = clinical_presentation(incubation_period = Dirac(0.0), prob_asymptomatic = 0.0)
    process = BranchingProcess(Poisson(2.0), Exponential(3.0))
    district(person) = person.state[:district]

    @testset "doses per district, on a model with no population" begin
        budget = PerGroup(1 => 3.0, 2 => 5.0; group_key = :district)
        cc = CapacityConstrained(
            _pg_gv(:district; eligibility = OnSymptomOnset()); budget_per_period = budget
        )
        spec = ModelSpec(
            process; interventions = [cc],
            attributes = [clinical, groups(2; key = :district)]
        )
        state = simulate(spec; n_initial = 10, max_cases = 300, rng = StableRNG(1))
        vaccinated = filter(is_vaccinated, individuals(state))
        @test count(p -> district(p) == 1, vaccinated) == 3
        @test count(p -> district(p) == 2, vaccinated) == 5
        @test capacity_usage(cc, state, state.max_infection_time, 1) ==
            (used = 3, available = 3.0)
        @test capacity_usage(cc, state, state.max_infection_time, 2) ==
            (used = 5, available = 5.0)
    end

    @testset "places per district" begin
        hc = HeldCapacity(
            Isolation(delay = Exponential(1.0), duration = 6.0);
            capacity = PerGroup(1 => 1, 2 => 2; group_key = :district)
        )
        spec = ModelSpec(
            process; interventions = [hc],
            attributes = [clinical, groups(2; key = :district)]
        )
        for seed in 1:3
            state = simulate(spec; n_initial = 10, max_cases = 200, rng = StableRNG(seed))
            for t in 0.0:1.0:30.0
                @test held_usage(hc, state, t, 1).held <= 1
                @test held_usage(hc, state, t, 2).held <= 2
            end
            @test any(p -> district(p) == 2 && isfinite(isolation_time(p)), individuals(state))
        end
    end

    @testset "a person with no such attribute, or a group without a budget, is an error" begin
        cc(budget) = CapacityConstrained(
            _pg_gv(:district; eligibility = OnSymptomOnset()); budget_per_period = budget
        )
        run(ivs, attributes) = simulate(
            ModelSpec(process; interventions = ivs, attributes);
            n_initial = 10, max_cases = 50, rng = StableRNG(1)
        )
        @test_throws ArgumentError run(
            [cc(PerGroup(1 => 1.0; group_key = :district))], [clinical, groups(2; key = :district)]
        )
        @test_throws ArgumentError run(
            [cc(PerGroup(1 => 1.0, 2 => 1.0; group_key = :ward))],
            [clinical, groups(2; key = :district)]
        )
    end
end

@testset "A budget per attribute group is refused where a campaign doses types" begin
    spec(budget) = ModelSpec(
        BranchingProcess(
            _PG_MATRIX, R -> Poisson(R), DiscreteNonParametric([14], [1.0]);
            population = Population([40_000, 160_000]; groups = _PG_NAMES)
        );
        interventions = [CapacityConstrained(_pg_gv(:type); budget_per_period = budget)]
    )
    err = try
        EpiBranch.count_rule(
            spec(PerGroup(:under5 => 100.0, :over5 => 30.0; group_key = :age))
        )
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("group_key = :type", err.msg)
end
