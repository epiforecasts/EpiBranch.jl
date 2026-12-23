using Test
using EpiBranch

@testset "names the extending guides point to are public" begin
    guides = joinpath(@__DIR__, "..", "docs", "src", "tutorials")
    for file in ("extending.md", "extending-reference.md", "writing-interventions.md")
        text = read(joinpath(guides, file), String)
        names = unique(m.captures[1] for m in eachmatch(r"EpiBranch\.([A-Za-z][A-Za-z0-9_!]*)", text))
        names = filter(n -> !endswith(n, "_"), names)
        @test !isempty(names)
        for name in names
            @test Base.ispublic(EpiBranch, Symbol(name))
        end
    end
end
