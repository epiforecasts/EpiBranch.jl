using Test
using ExplicitImports
using EpiBranch
using EpiNetwork

@testset "EpiNetwork uses only public EpiBranch names" begin
    graphs_ext = Base.get_extension(EpiNetwork, :EpiNetworkGraphsExt)
    @test graphs_ext !== nothing
    for mod in (EpiNetwork, graphs_ext)
        @test check_all_explicit_imports_are_public(mod) === nothing
        @test check_all_qualified_accesses_are_public(mod) === nothing
    end
end

# The test files reach into EpiNetwork's own internals, so those are ignored;
# a name of EpiBranch's that is not public is not.
module PublicApiTestScope
using EpiBranch, EpiNetwork, Distributions, StableRNGs, Graphs
end

@testset "EpiNetwork tests use only public EpiBranch names" begin
    own = Tuple(names(EpiNetwork; all = true))
    for file in readdir(@__DIR__; join = true)
        startswith(basename(file), "test_") || continue
        @test check_all_qualified_accesses_are_public(
            PublicApiTestScope, file; from = (EpiBranch,), ignore = own
        ) === nothing
    end
end
