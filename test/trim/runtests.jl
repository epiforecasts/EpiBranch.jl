using Pkg
Pkg.instantiate()

using Test
using Distributions
using EpiBranch
using JuliaC

# Offspring and delay families, by the integer codes of `trim/entry.jl`.
function offspring(kind, p1, p2)
    kind == 0 && return Poisson(p1)
    kind == 1 && return EpiBranch.NegBin(p1, p2)
    kind == 2 && return EpiBranch.PoissonLognormal(p1, p2)
    return EpiBranch.PoissonWeibull(p1, p2)
end
function delay(kind, p1, p2)
    kind == 0 && return Exponential(p1)
    kind == 1 && return Gamma(p1, p2)
    kind == 2 && return LogNormal(p1, p2)
    return Weibull(p1, p2)
end
function chain_size_law(kind, p1, p2)
    return kind == 4 ? EpiBranch.PoissonGammaChainSize(p1, p2) :
        chain_size_distribution(offspring(kind, p1, p2))
end
multi_type(M, k) = EpiBranch.MultiTypeOffspring(
    M, isinf(k) ? (R -> Poisson(R)) : (R -> EpiBranch.NegBin(R, k))
)

# Each case is the name of a C function with its numbers, as the executable
# reads them, and the Julia result to compare with. A case with a matrix lists
# its entries column by column.
M2 = [1.5 0.3; 0.3 1.0]
M3 = [0.8 0.2 0.0; 0.5 0.4 0.0; 0.1 0.9 1.2]
sizes = [1, 2, 5, 1, 3, 1, 12]
lengths = [0, 1, 0, 2, 1, 0]
cases = [
    ("extinction_probability", [2.0, 0.5], extinction_probability(2.0, 0.5)),
    ("extinction_probability", [2.5, 0.16], extinction_probability(2.5, 0.16)),
    ("extinction_probability", [0.8, 0.5], extinction_probability(0.8, 0.5)),
    ("extinction_probability", [1.5, Inf], extinction_probability(1.5, Inf)),
    ("epidemic_probability", [2.5, 0.16], epidemic_probability(2.5, 0.16)),
    ("epidemic_probability", [1.5, Inf], epidemic_probability(1.5, Inf)),
    ("probability_contain", [2.5, 0.16, 0.5, 0.1], probability_contain(2.5, 0.16; ind_control = 0.5, pop_control = 0.1)),
    ("emergence_probability", [0.5, 2.0, 0.1, 0.5], emergence_probability(0.5, 2.0, 0.1; dist_fn = R -> EpiBranch.NegBin(R, 0.5))),
    ("emergence_probability", [0.5, 2.0, 0.1, Inf], emergence_probability(0.5, 2.0, 0.1)),
    ("proportion_transmission", [2.5, 0.16, 0.2], proportion_transmission(2.5, 0.16; prop_cases = 0.2)),
    ("proportion_cases_individual", [2.5, 0.16, 0.8], proportion_cases_individual(2.5, 0.16; prop_transmission = 0.8)),
    ("proportion_cases_offspring", [2.5, 0.16, 0.8], proportion_cases_offspring(2.5, 0.16; prop_transmission = 0.8)),
    ("proportion_cluster_size", [2.5, 0.16, 10], proportion_cluster_size(2.5, 0.16; cluster_size = 10)),
    ("heterogeneous_contact_R", [10.0, 15.0, 5.0, 0.01], collect(values(heterogeneous_contact_R(10.0, 15.0, 5.0, 0.01)))),
    ("end_of_outbreak_probability", [0.8, 0.5, 1, 2.0, 3.0, 14.0], end_of_outbreak_probability(0.8, 0.5, delay(1, 2.0, 3.0), 14.0)),
    ("end_of_outbreak_probability", [0.8, 0.5, 2, 1.6, 0.5, 9.0], end_of_outbreak_probability(0.8, 0.5, delay(2, 1.6, 0.5), 9.0)),
    ("end_of_outbreak_probability", [0.8, Inf, 3, 1.5, 6.0, 9.0], end_of_outbreak_probability(Poisson(0.8), delay(3, 1.5, 6.0), 9.0)),
    ("end_of_outbreak_probability", [0.8, 0.5, 0, 5.0, 0.0, 0.0], end_of_outbreak_probability(0.8, 0.5, delay(0, 5.0, 0.0), 0.0)),
    ("household_final_size", [4, 0, 8.0, 0.0, 6.0, 1], probs(household_final_size(4, delay(0, 8.0, 0.0), 6.0))),
    ("household_final_size", [6, 1, 2.0, 3.0, 5.0, 2], probs(household_final_size(6, delay(1, 2.0, 3.0), 5.0; n_initial = 2))),
    ("reproduction_number", [0, 1.3, 0.0], reproduction_number(offspring(0, 1.3, 0.0))),
    ("reproduction_number", [1, 2.5, 0.16], reproduction_number(offspring(1, 2.5, 0.16))),
    ("reproduction_number", [2, -0.5, 1.0], reproduction_number(offspring(2, -0.5, 1.0))),
    ("reproduction_number", [3, 0.7, 0.5], reproduction_number(offspring(3, 0.7, 0.5))),
    ("reproduction_number_multi_type", [2, 0.5, vec(M2)...], reproduction_number(multi_type(M2, 0.5))),
    ("reproduction_number_multi_type", [3, Inf, vec(M3)...], reproduction_number(multi_type(M3, Inf))),
    ("extinction_probability_multi_type", [2, 0.5, vec(M2)...], extinction_probability(multi_type(M2, 0.5))),
    ("extinction_probability_multi_type", [3, 0.3, vec(M3)...], extinction_probability(multi_type(M3, 0.3))),
]
# Chain-size and chain-length laws for every offspring code.
for (kind, p1, p2) in [
            (0, 0.8, 0.0), (1, 0.8, 0.5), (1, 2.5, 0.16), (2, -0.5, 0.8),
            (3, 0.7, 0.5), (4, 2.0, 0.8),
        ], size in (1, 5)
    law = chain_size_law(kind, p1, p2)
    push!(cases, ("chain_size_logpdf", [kind, p1, p2, size], logpdf(law, size)))
    push!(
        cases,
        ("chain_size_loglik", [kind, p1, p2, sizes...], loglikelihood(EpiBranch.ChainSizes(sizes), law))
    )
end
for (kind, p1, p2) in [(0, 0.6, 0.0), (1, 0.8, 0.5)], n_initial in (1, 3)
    push!(
        cases,
        (
            "chain_length_loglik", [kind, p1, p2, n_initial, lengths...],
            loglikelihood(EpiBranch.ChainLengths(lengths), offspring(kind, p1, p2); n_initial),
        )
    )
end

# Arguments the Julia function rejects; the executable gives NaN for them.
bad = [
    "extinction_probability -1.0 0.5",
    "probability_contain 2.5 0.16 1.5 0.1",
    "emergence_probability 0.5 2.0 2.0 0.5",
    "proportion_transmission 2.5 0.16 1.0",
    "proportion_cluster_size 2.5 0.16 0",
    "heterogeneous_contact_R 10 -1 5 0.01",
    "end_of_outbreak_probability 0.8 0.5 9 2.0 3.0 14.0",
    "household_final_size 0 0 8.0 0.0 6.0 1",
    "reproduction_number 1 2.5 -1.0",
    "extinction_probability_multi_type 2 -0.5 1.5 0.3 0.3 1.0",
    "chain_size_logpdf 1 -0.8 0.5 3",
    "chain_size_loglik 9 0.8 0.5 1 2",
    "chain_length_loglik 1 1.5 0.5 1 0 1",
    "chain_length_loglik 2 0.5 0.5 1 0 1",
]

@testset "Closed forms compile under juliac --trim=safe" begin
    exe = joinpath(mktempdir(), "epibranch" * (Sys.iswindows() ? ".exe" : ""))
    image = ImageRecipe(;
        output_type = "--output-exe", file = joinpath(@__DIR__, "main.jl"),
        trim_mode = "safe", project = @__DIR__
    )
    link = LinkRecipe(; image_recipe = image, outname = exe)
    compile_products(image)
    link_products(link)
    @test isfile(exe)

    lines = [join([name; string.(a)], ' ') for (name, a, _) in cases]
    out = split(read(`$exe $lines`, String), '\n'; keepempty = false)
    @test length(out) == length(cases)
    for ((name, a, expected), line) in zip(cases, out)
        got = parse.(Float64, split(line, ' '))
        @test got ≈ collect(Float64, expected isa Number ? [expected] : expected) rtol = 1.0e-12
    end

    out = split(read(`$exe $bad`, String), '\n'; keepempty = false)
    @test length(out) == length(bad)
    for line in out
        @test all(isnan, parse.(Float64, split(line, ' ')))
    end
end
