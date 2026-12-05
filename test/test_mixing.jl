using Distributions
using StableRNGs

@testset "MixingProcess (mass action between mixing groups)" begin
    @testset "construction and show" begin
        rate = (from, to) -> 0.0
        m = MixingProcess(; population_size = 100, rate)
        @test m isa MixingProcess
        @test m.mixing_by == ()
        @test m.from === nothing
        @test m.until == (:recovered, :died, :isolated)
        @test EpiBranch.population_size(m) == 100

        @test_throws ArgumentError MixingProcess(; population_size = 0, rate)

        shown = repr(MixingProcess(; population_size = 10, mixing_by = (:age_band,), rate))
        @test occursin("MixingProcess", shown)
        @test occursin("age_band", shown)
    end

    @testset "mixing_by = () reproduces HomogeneousProcess exactly" begin
        # The homogeneous model is the one-group special case of structured
        # mixing, called with the same pair rate, population and seed: the two
        # must agree case for case, not just in distribution.
        N = 500
        β = 2.0
        prog = sir(Exponential(1.0))
        rate = (from, to) -> β / N

        homog = simulate(
            ModelSpec(
                HomogeneousProcess(; transmission_rate = β, population_size = N);
                progression = prog
            );
            n_initial = 5, rng = StableRNG(1)
        )
        mixed = simulate(
            ModelSpec(MixingProcess(; population_size = N, rate); progression = prog);
            n_initial = 5, rng = StableRNG(1)
        )
        @test mixed.cumulative_cases == homog.cumulative_cases
        @test mixed.extinct == homog.extinct
        @test isequal(
            [i.infection_time for i in individuals(mixed)],
            [i.infection_time for i in individuals(homog)]
        )
    end

    @testset "calendar scales MixingProcess exactly as it does HomogeneousProcess" begin
        # `HomogeneousProcess` folds a calendar schedule given as its
        # `transmission_rate` into a rate of 1/N and that same schedule; built
        # that way directly, `MixingProcess`'s own `calendar` must agree case
        # for case, not just in distribution.
        N = 500
        schedule = Steps([2.0], [0.4, 1.5])
        prog = sir(Exponential(1.0))

        homog = simulate(
            ModelSpec(
                HomogeneousProcess(; transmission_rate = schedule, population_size = N);
                progression = prog
            );
            n_initial = 5, rng = StableRNG(1)
        )
        mixed = simulate(
            ModelSpec(
                MixingProcess(; population_size = N, rate = (from, to) -> 1 / N, calendar = schedule);
                progression = prog
            );
            n_initial = 5, rng = StableRNG(1)
        )
        @test mixed.cumulative_cases == homog.cumulative_cases
        @test isequal(
            [i.infection_time for i in individuals(mixed)],
            [i.infection_time for i in individuals(homog)]
        )
    end

    @testset "asymmetric mixing orders attack rates" begin
        # Band 1 mixes far more than band 2, so it suffers the higher attack
        # rate; the race engine's own statistics are tested in
        # test_homogeneous.jl, this only checks MixingProcess wires attributes
        # and rate through to it.
        N = 2000
        M = [3.0 0.5; 0.5 0.5]
        band = (rng, ind) -> (ind.state[:age_band] = ind.id <= N ÷ 2 ? 1 : 2)
        rate = (from, to) -> M[to[1], from[1]] / (N ÷ 2)
        prog = sir(Exponential(1.0))
        state = simulate(
            ModelSpec(
                MixingProcess(; population_size = N, mixing_by = (:age_band,), rate);
                progression = prog, attributes = band
            );
            n_initial = 10, rng = StableRNG(1)
        )
        band1 = [ind for ind in individuals(state) if ind.state[:age_band] == 1]
        band2 = [ind for ind in individuals(state) if ind.state[:age_band] == 2]
        @test count(is_infected, band1) / length(band1) >
            count(is_infected, band2) / length(band2)
    end

    @testset "vaccinating by patch" begin
        # `GroupVaccination` finds a case's group through `group_key` rather
        # than through a named contact, which `MixingProcess` has none of;
        # the same `:patch` attribute that drives the mixing structure
        # doubles as the group, so a symptomatic case in a patch vaccinates
        # the rest of it.
        N = 1000
        patch = (rng, ind) -> (ind.state[:patch] = ind.id <= N ÷ 2 ? 1 : 2)
        rate = (from, to) -> 2.0 / (N ÷ 2)
        prog = sir(Exponential(1.0))
        clinical = clinical_presentation(
            incubation_period = Dirac(0.0), prob_asymptomatic = 0.0
        )
        gv = GroupVaccination(
            efficacy = 1.0, eligibility = OnSymptomOnset(),
            group_key = :patch, dose_delay = 0.0
        )
        process = MixingProcess(; population_size = N, mixing_by = (:patch,), rate)
        state = simulate(
            ModelSpec(
                process; progression = prog, attributes = [patch, clinical],
                interventions = [gv]
            );
            n_initial = 5, rng = StableRNG(1)
        )
        @test any(is_vaccinated, individuals(state))
    end

    @testset "from override and derivation from progression" begin
        rate = (from, to) -> 0.0
        # With no latent transition the window opens at :infection.
        @test EpiBranch.infectious_from(sir(1.0)) === :infection
        # A latent transition moves the window's open state to :infectious.
        seir = [
            Transition(:infectious; from = :infection, delay = 1.0),
            Transition(:recovered; from = :infectious, delay = 1.0, terminal = true),
        ]
        @test EpiBranch.infectious_from(seir) === :infectious
        # An explicit `from` overrides the derivation.
        m = MixingProcess(; population_size = 10, rate, from = :infection)
        @test m.from === :infection
    end

    @testset "termination controls on the structured population" begin
        rate = (from, to) -> 2.0 / 200
        prog = sir(1.0)
        spec = ModelSpec(MixingProcess(; population_size = 200, rate); progression = prog)
        # An explicit, non-default max_cases now caps the population, with no
        # warning that it had no effect.
        capped = @test_logs simulate(spec; n_initial = 3, max_cases = 50, rng = StableRNG(1))
        @test capped.cumulative_cases == 50
        @test !is_extinct(capped)
        # No termination keyword set → no warning, and the default stays off.
        @test_logs simulate(spec; n_initial = 3, rng = StableRNG(1))
        @test !EpiBranch.honours_termination_controls(
            MixingProcess(; population_size = 10, rate)
        )
    end

    @testset "n_initial is validated" begin
        rate = (from, to) -> 0.0
        prog = sir(1.0)
        spec = ModelSpec(MixingProcess(; population_size = 10, rate); progression = prog)
        @test_throws ArgumentError simulate(spec; n_initial = 0, rng = StableRNG(1))
        @test_throws ArgumentError simulate(spec; n_initial = 11, rng = StableRNG(1))
    end

    @testset "condition retries through the public simulate_once seam" begin
        rate = (from, to) -> 2.0 / 500
        prog = sir(1.0)
        spec = ModelSpec(MixingProcess(; population_size = 500, rate); progression = prog)
        state = simulate(spec; condition = 100:500, n_initial = 5, rng = StableRNG(1))
        @test state.cumulative_cases in 100:500
    end

    @testset "initial_cases seeds the chosen people" begin
        # No transmission, so only the seeded people are ever infected.
        model = ModelSpec(
            MixingProcess(;
                population = Population([100, 100]), mixing_by = (:community,),
                rate = (a, b) -> 0.0
            );
            progression = sir(1.0)
        )
        state = simulate(model; initial_cases = [1, 101], rng = StableRNG(1))
        infected = [ind.id for ind in state.individuals if haskey(ind.state, :index) && ind.state[:index]]
        @test sort(infected) == [1, 101]
        @test state.cumulative_cases == 2

        @test simulate(model; initial_cases = Int[], rng = StableRNG(1)).cumulative_cases == 0
        @test_throws ArgumentError simulate(model; initial_cases = [201])
        @test_throws ArgumentError simulate(model; initial_cases = [1], n_initial = 1)

        # Within-community transmission only: an outbreak stays in the seeded person's community.
        within = ModelSpec(
            MixingProcess(;
                population = Population([100, 100]), mixing_by = (:community,),
                rate = (a, b) -> a == b ? 0.05 : 0.0
            );
            progression = sir(1.0)
        )
        state = simulate(within; initial_cases = [1], rng = StableRNG(2))
        infected = [ind for ind in state.individuals if !isnan(ind.infection_time)]
        @test length(infected) > 10
        @test all(ind.state[:community] == state.individuals[1].state[:community] for ind in infected)
    end
end
