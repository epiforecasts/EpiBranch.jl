using Test
using EpiApproximations
using EpiBranch

@testset "EpiApproximations.jl" begin
    include("test_population_dynamics.jl")
    include("test_mixing_population_dynamics.jl")
    include("test_mixing_vaccination.jl")
    include("test_hybrid.jl")
    include("test_per_group.jl")
    include("test_engine_support.jl")
end
