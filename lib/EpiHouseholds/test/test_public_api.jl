using Test
using ExplicitImports
using EpiBranch
using EpiHouseholds

@testset "EpiHouseholds uses only public EpiBranch names" begin
    allowed = ()
    @test check_all_explicit_imports_are_public(EpiHouseholds; ignore = allowed) === nothing
    @test check_all_qualified_accesses_are_public(EpiHouseholds; ignore = allowed) === nothing
end

# Names defined in the package itself are ignored; any non-public EpiBranch name is flagged.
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
