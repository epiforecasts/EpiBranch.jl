using Test
using Distributions
using StableRNGs
using EpiBranch: seed_candidates!, _seed_external!, _check_obs_end,
    check_finite_obs_end, populate!, merge_stretches, state_pair_kernel, validate_community_hazard
using Random

# Stand-in for a simulation state: every member is already realised with unit
# susceptibility.
struct SeedState end
EpiBranch._realised!(::SeedState, id::Int) = (; susceptibility = 1.0)

@testset "Seeding helpers" begin
    members = collect(1:6)
    state = SeedState()
    place_at_first!(best, members, rng) = (best[1] = 0.0; nothing)

    @testset "validate_community_hazard" begin
        @test validate_community_hazard(1, 3, 30) === (1.0, 30.0)
        @test validate_community_hazard(Gamma(2.0, 3.0), 3, Inf) == (Gamma(2.0, 3.0), Inf)
        @test_throws DimensionMismatch validate_community_hazard([0.1, 0.2], 3, 30)
        @test_throws ArgumentError validate_community_hazard(0.1, 3, -1)
    end

    @testset "_check_obs_end" begin
        @test _check_obs_end(30) === 30.0
        @test _check_obs_end(Inf) == Inf
        @test_throws ArgumentError _check_obs_end(-1)
        @test_throws ArgumentError _check_obs_end(NaN)
    end

    @testset "check_finite_obs_end" begin
        @test check_finite_obs_end(0.1, 30.0) === nothing
        @test check_finite_obs_end(0.0, Inf) === nothing
        @test_throws ArgumentError check_finite_obs_end(0.1, Inf)
    end

    @testset "merge_stretches" begin
        unsorted = [(5.0, 6.0), (0.0, 2.0), (1.0, 3.0), (3.0, 4.0)]
        @test merge_stretches(unsorted) == [(0.0, 4.0), (5.0, 6.0)]
        @test unsorted[1] == (5.0, 6.0)
    end

    @testset "_seed_external!" begin
        best = fill(Inf, 6)
        _seed_external!(best, members, state, Exponential(1.0), 1.0e6, StableRNG(1))
        @test all(isfinite, best)

        # Skipped members and draws beyond the window stay unseeded.
        best = fill(Inf, 6)
        _seed_external!(
            best, members, state, Exponential(1.0), 1.0e6, StableRNG(1), (2, 3)
        )
        @test isinf(best[2]) && isinf(best[3])
        @test isfinite(best[1])

        best = fill(Inf, 6)
        _seed_external!(best, members, state, Exponential(1.0), -1.0, StableRNG(1))
        @test all(isinf, best)
    end

    @testset "seed_candidates!" begin
        # Chosen cases at time 0 and no hazard: nothing else is seeded.
        best = fill(Inf, 6)
        seed_candidates!(
            place_at_first!, best, members, state, 0.0, 10.0, StableRNG(1), [2, 4]
        )
        @test best[2] == 0 && best[4] == 0
        @test count(isfinite, best) == 2

        # A set of chosen cases and a hazard: the rest are drawn.
        best = fill(Inf, 6)
        seed_candidates!(
            place_at_first!, best, members, state, Exponential(1.0), 1.0e6,
            StableRNG(1), Set([2])
        )
        @test best[2] == 0
        @test all(isfinite, best)

        # No chosen cases: the hazard alone seeds the table.
        best = fill(Inf, 6)
        seed_candidates!(
            place_at_first!, best, members, state, Exponential(1.0), 1.0e6,
            StableRNG(1), nothing
        )
        @test all(isfinite, best)

        # Neither: the structure places the index cases itself.
        best = fill(Inf, 6)
        seed_candidates!(
            place_at_first!, best, members, state, 0.0, 10.0, StableRNG(1), nothing
        )
        @test best[1] == 0.0
        @test count(isfinite, best) == 1
    end

    @testset "populate!" begin
        mk() = SimulationState(
            Individual{Float64}[], Int[], 0, Xoshiro(1), 4, true,
            NoPopulation(), 100.0, NoAttributes(),
            EpiBranch.AbstractClinicalTransition[]
        )
        eager = populate!(mk(), 4, (), true)
        @test length(eager.individuals) == 4
        @test eager.lazy === nothing

        lazy = populate!(mk(), 4, (), false)
        @test length(lazy.individuals) == 4
        @test lazy.lazy !== nothing
    end

    @testset "state_pair_kernel" begin
        ind = Individual(; id = 1, state = Dict{Symbol, Any}(:infected => true))
        ind.infection_time = 2.0
        state = SimulationState(
            [ind], Int[], 0, Xoshiro(1), 1, true, NoPopulation(), 100.0,
            NoAttributes(), EpiBranch.AbstractClinicalTransition[]
        )
        d = Exponential(2.0)
        @test state_pair_kernel(d, 1, 2, state, :infection) === d
        @test state_pair_kernel((i, j) -> Exponential(i + j), 1, 2, state, :infection) ==
            Exponential(3.0)
    end
end
