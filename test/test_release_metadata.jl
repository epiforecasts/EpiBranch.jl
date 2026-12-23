using TOML

@testset "Version agrees across release files" begin
    root = normpath(joinpath(@__DIR__, ".."))
    version = TOML.parsefile(joinpath(root, "Project.toml"))["version"]
    citation = read(joinpath(root, "CITATION.cff"), String)
    cff_version = match(r"^version:\s*\"?([^\s\"]+)\"?\s*$"m, citation)
    @test cff_version !== nothing
    @test cff_version.captures[1] == version

    changelog = read(joinpath(root, "CHANGELOG.md"), String)
    link = "\n[$version]: https://github.com/epiforecasts/EpiBranch.jl/releases/tag/v$version"
    @test occursin(link, changelog)
end
