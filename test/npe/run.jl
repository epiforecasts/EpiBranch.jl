# Runs a small version of the code in docs/src/tutorials/neural-posterior-estimation.md,
# which the docs build does not run. It reads the code blocks from the page, so the
# page and this check cannot drift apart. Run with:
#   julia --project=test/npe -t 4 test/npe/run.jl
# Before the first run, install the dependencies with
#   julia --project=test/npe -e 'using Pkg; Pkg.instantiate()'
# The `[sources]` entry in test/npe/Project.toml points at this checkout.
using Test

page = read(
    joinpath(
        @__DIR__, "..", "..", "docs", "src", "tutorials",
        "neural-posterior-estimation.md"
    ), String
)
blocks = [m.captures[1] for m in eachmatch(r"```julia\n(.*?)```"s, page)]

# Shrink the training set, the study sizes and the calibration so that it runs quickly.
shrink = [
    "K = 100_000" => "K = 500",
    "sizes = 10:200" => "sizes = 5:10",
    "N, bins, K_sbc = 1000, 20, 1000" => "N, bins, K_sbc = 100, 5, 20",
    "stopping_epochs = 20" => "stopping_epochs = 2",
    "foreach(n -> println(sbc(estimator, n)), (10, 20, 40, 80, 160))" =>
        "results = [sbc(estimator, n) for n in (5, 10)]",
    "sizes = 80:80" => "sizes = 8:8",
]
function shrunk(blocks, shrink)
    code = join(blocks, "\n")
    for (from, to) in shrink
        occursin(from, code) || error("the tutorial no longer contains: $from")
        code = replace(code, from => to)
    end
    return code
end
code = shrunk(blocks, shrink)

@testset "Neural posterior estimation tutorial" begin
    mod = Module(:NPETutorial)
    Core.eval(mod, :(using Base: include))
    Base.include_string(mod, code, "neural-posterior-estimation.md")
    results = Core.eval(mod, :results)
    @test length(results) == 2
    @test all(r -> all(isfinite, r.pvalue) && all(0 .<= r.coverage .<= 1), results)
    draws = Core.eval(mod, :draws)
    @test size(draws) == (3, 1000)
    @test all(0.3 .<= draws[3, :] .<= 1)
end
