using Test
using EpiNetwork
using EpiBranch
using Distributions
using StableRNGs
using Graphs

@testset "EpiNetwork.jl" begin
    include("test_network_process.jl")
    include("test_graphs_ext.jl")
    include("test_network_likelihood.jl")
    include("test_routed_network_likelihood.jl")
    include("test_vaccine_likelihood.jl")
end

include("test_likelihood_composition.jl")
include("test_actions.jl")
include("test_pair_kernels.jl")
include("test_public_api.jl")
