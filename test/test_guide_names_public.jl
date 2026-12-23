using Test
using EpiBranch

# The guides for extending the package tell an author to define or link
# `EpiBranch.name`, so every such name must be exported or declared public.
@testset "names the extending guides point to are public" begin
    guides = joinpath(@__DIR__, "..", "docs", "src", "tutorials")
    for file in ("extending.md", "extending-reference.md", "writing-interventions.md")
        text = read(joinpath(guides, file), String)
        names = unique(m.captures[1] for m in eachmatch(r"EpiBranch\.([A-Za-z][A-Za-z0-9_!]*)", text))
        # A trailing underscore is a name prefix such as `dose_*`, not a name.
        names = filter(n -> !endswith(n, "_"), names)
        @test !isempty(names)
        for name in names
            @test Base.ispublic(EpiBranch, Symbol(name))
        end
    end
end
