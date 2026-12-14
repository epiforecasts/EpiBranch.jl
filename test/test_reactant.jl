# Reactant pins Enzyme to an older release than the rest of the test
# environment resolves. That breaks the reverse-mode Enzyme tests, so Reactant
# has its own environment and runs in a subprocess.
@testset "Reactant environment" begin
    script = joinpath(@__DIR__, "reactant", "runtests.jl")
    project = joinpath(@__DIR__, "reactant")
    @test success(pipeline(`$(Base.julia_cmd()) --project=$project $script`; stdout = stdout, stderr = stderr))
end
