include(joinpath(@__DIR__, "testutils", "continuous_actions.jl"))
test_continuous_vaccine_actions(
    k -> NetworkProcess([[j for j in 1:4 if j != i] for i in 1:4], k)
)

include(joinpath(@__DIR__, "testutils", "structured_likelihood.jl"))
test_structured_composition(k -> NetworkProcess([[2], [1]], k), network_infections)
