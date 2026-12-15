using Pkg
const ROOT = joinpath(@__DIR__, "..", "..")
Pkg.develop(PackageSpec(path = ROOT))
Pkg.instantiate()

using Test
using Distributions
using EpiBranch

@testset "Closed forms compile under juliac --trim=safe" begin
    juliac = joinpath(Sys.BINDIR, "..", "share", "julia", "juliac", "juliac.jl")
    if !isfile(juliac)
        # Only Julia 1.12 bundles juliac.jl.
        @test_skip false
    else
        exe = joinpath(mktempdir(), "epibranch" * (Sys.iswindows() ? ".exe" : ""))
        # Julia 1.12 requires `--experimental` for `--trim`. Later releases
        # may reject the flag, so the build is retried without it. The build
        # output is shown.
        built = false
        for flags in (["--experimental"], String[])
            build = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project())
                $juliac --output-exe $exe --trim=safe $flags
                $(joinpath(@__DIR__, "main.jl"))`
            built = success(pipeline(build; stdout = stdout, stderr = stderr))
            built && break
        end
        @test built

        cases = [
            ("extinction_probability", [2.0, 0.5]),
            ("extinction_probability", [2.5, 0.16]),
            ("extinction_probability", [0.8, 0.5]),
            ("extinction_probability", [1.5, Inf]),
            ("probability_contain", [2.5, 0.16, 0.5, 0.1]),
            ("proportion_transmission", [2.5, 0.16, 0.2]),
            ("proportion_cases_individual", [2.5, 0.16, 0.8]),
            ("chain_size_logpdf", [0.8, 0.5, 5.0]),
            ("chain_size_logpdf", [0.8, 0.5, 1.0]),
        ]
        reference = Dict(
            "extinction_probability" => (R, k) -> extinction_probability(R, k),
            "probability_contain" => (R, k, i, p) -> probability_contain(
                R, k; ind_control = i, pop_control = p
            ),
            "proportion_transmission" => (R, k, p) -> proportion_transmission(
                R, k; prop_cases = p
            ),
            "proportion_cases_individual" => (R, k, p) -> proportion_cases_individual(
                R, k; prop_transmission = p
            ),
            "chain_size_logpdf" => (R, k, x) -> logpdf(
                chain_size_distribution(NegBin(R, k)), Int(x)
            )
        )
        args = [join([name; string.(a)], ' ') for (name, a) in cases]
        out = split(read(`$exe $args`, String), '\n'; keepempty = false)
        @test length(out) == length(cases)
        for ((name, a), line) in zip(cases, out)
            @test parse(Float64, line) ≈ reference[name](a...) rtol = 1.0e-12
        end

        bad = split(read(`$exe "extinction_probability -1.0 0.5"`, String), '\n'; keepempty = false)
        @test isnan(parse(Float64, only(bad)))
    end
end
