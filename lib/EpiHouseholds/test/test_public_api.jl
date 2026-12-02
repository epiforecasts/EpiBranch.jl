using Test
using ExplicitImports
using EpiBranch
using EpiHouseholds

@testset "EpiHouseholds uses only public EpiBranch names" begin
    allowed = ()
    @test check_all_explicit_imports_are_public(EpiHouseholds; ignore = allowed) === nothing
    @test check_all_qualified_accesses_are_public(EpiHouseholds; ignore = allowed) === nothing
end
