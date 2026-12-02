using Test
using ExplicitImports
using EpiBranch
using EpiHouseholds

# EpiHouseholds builds on EpiBranch's public extension API only, so a structure
# written outside the package can do the same. A name added to `allowed` is a
# private EpiBranch name the package has started to use.
@testset "EpiHouseholds uses only public EpiBranch names" begin
    allowed = ()
    @test check_all_explicit_imports_are_public(EpiHouseholds; ignore = allowed) === nothing
    @test check_all_qualified_accesses_are_public(EpiHouseholds; ignore = allowed) === nothing
end
