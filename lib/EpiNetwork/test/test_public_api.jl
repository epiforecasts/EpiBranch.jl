using Test
using ExplicitImports
using EpiBranch
using EpiNetwork

# EpiNetwork builds on EpiBranch's public extension API only, so a structure
# written outside the package can do the same. A name added to `allowed` is a
# private EpiBranch name the package has started to use.
@testset "EpiNetwork uses only public EpiBranch names" begin
    allowed = ()
    graphs_ext = Base.get_extension(EpiNetwork, :EpiNetworkGraphsExt)
    @test graphs_ext !== nothing
    for mod in (EpiNetwork, graphs_ext)
        @test check_all_explicit_imports_are_public(mod; ignore = allowed) === nothing
        @test check_all_qualified_accesses_are_public(mod; ignore = allowed) === nothing
    end
end
