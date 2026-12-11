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

# Shrink the training sets, the study sizes, the checks and the reference chains so that it
# runs quickly.
shrink = [
    "K = 100_000" => "K = 500",
    "stopping_epochs = 20" => "stopping_epochs = 2",
    "savepath = \"npe_estimator_\$(d)_\$(seed)\"" => "savepath = joinpath(mktempdir(), \"estimator\")",
    "sizes = 10:200" => "sizes = 5:10",
    "sizes = 80:80" => "sizes = 8:8",
    "results = [sbc(members, n) for n in (10, 20, 40, 80, 160)]" =>
        "results = [sbc(members, n; K_sbc = 20, N = 99) for n in (5, 10)]",
    "rand(1000)) for _ in 1:4000]" => "rand(20)) for _ in 1:200]",
    "comparison = map(1:10)" => "comparison = map(1:1)",
    "reported_study(rng, [θ; 1.0], 40)" => "reported_study(rng, [θ; 1.0], 5)",
    "draws = 4000, burnin = 1000" => "draws = 60, burnin = 10",
    "N = 4000)[:, :, 1]" => "N = 100)[:, :, 1]",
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
    @test all(r -> all(0 .<= r.coverage .<= 1) && all(0 .<= r.ranks .< 1), results)
    draws = Core.eval(mod, :draws)
    @test size(draws) == (3, 999)
    @test all(0.3 .<= draws[3, :] .<= 1)
    comparison = Core.eval(mod, :comparison)
    @test length(comparison) == 1
    @test all(isfinite, comparison[1].rhat)
end
