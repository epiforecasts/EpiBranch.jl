using Test
using ExplicitImports
using EpiBranch
using EpiNetwork

@testset "EpiNetwork uses only public EpiBranch names" begin
    graphs_ext = Base.get_extension(EpiNetwork, :EpiNetworkGraphsExt)
    @test graphs_ext !== nothing
    for mod in (EpiNetwork, graphs_ext)
        @test check_all_explicit_imports_are_public(mod) === nothing
        # `_TracedProposals` extends the private run-continuation hooks of the
        # built-in route, which are not part of the public contract.
        @test check_all_qualified_accesses_are_public(
            mod; ignore = (:resumable_route, :resume_route!)
        ) === nothing
    end
end
