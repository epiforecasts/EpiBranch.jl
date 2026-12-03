using Test
using ExplicitImports
using EpiBranch
using EpiHouseholds

@testset "EpiHouseholds uses only public EpiBranch names" begin
    allowed = ()
    @test check_all_explicit_imports_are_public(EpiHouseholds; ignore = allowed) === nothing
    @test check_all_qualified_accesses_are_public(EpiHouseholds; ignore = allowed) === nothing
end

# The test files reach into EpiHouseholds' own internals, so those are ignored;
# a name of EpiBranch's that is not public is not.
module PublicApiTestScope
using EpiBranch, EpiHouseholds, Distributions, StableRNGs
end

@testset "EpiHouseholds tests use only public EpiBranch names" begin
    own = Tuple(names(EpiHouseholds; all = true))
    for file in readdir(@__DIR__; join = true)
        startswith(basename(file), "test_") || continue
        @test check_all_qualified_accesses_are_public(
            PublicApiTestScope, file; from = (EpiBranch,), ignore = own
        ) === nothing
    end
end
