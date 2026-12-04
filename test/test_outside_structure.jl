using DataFrames: nrow
using ExplicitImports

# The structure in testutils/outside_structure.jl is evaluated in a scope with
# only `using EpiBranch`, as a package outside EpiBranch would have it.
const OUTSIDE_STRUCTURE_FILE = joinpath(@__DIR__, "testutils", "outside_structure.jl")
module OutsideStructureScope
    using EpiBranch, Distributions
    include(joinpath(@__DIR__, "testutils", "outside_structure.jl"))
end

@testset "A structure written outside the package" begin
    ring = OutsideStructureScope.RingProcess(8, Exponential(0.5))
    model = ModelSpec(
        ring;
        progression = [Transition(:recovered; from = :infection, delay = 10.0, terminal = true)]
    )

    @testset "simulates on the shared race" begin
        state = simulate(model; n_initial = 1, rng = StableRNG(1))
        @test state.cumulative_cases == 8
        @test nrow(linelist(state)) == 8
    end

    @testset "takes isolation from the intervention seams" begin
        isolating = ModelSpec(
            ring;
            progression = [Transition(:recovered; from = :infection, delay = 10.0, terminal = true)],
            interventions = [Isolation(delay = Dirac(0.0), duration = Inf)],
            attributes = clinical_presentation(incubation_period = Dirac(0.0))
        )
        state = simulate(isolating; n_initial = 1, rng = StableRNG(1))
        @test state.cumulative_cases == 1
    end

    # Without the `public` keyword (before Julia 1.11) only exported names count
    # as public, and the seams are public but not exported.
    @testset "reaches EpiBranch only through public names" begin
        if VERSION >= v"1.11"
            @test check_all_explicit_imports_are_public(
                OutsideStructureScope, OUTSIDE_STRUCTURE_FILE
            ) === nothing
            @test check_all_qualified_accesses_are_public(
                OutsideStructureScope, OUTSIDE_STRUCTURE_FILE
            ) === nothing
        else
            @test_skip true
        end
    end
end
