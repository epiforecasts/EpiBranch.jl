using Test
using EpiBranch

# `public` and `Base.ispublic` exist from Julia 1.11.
if VERSION >= v"1.11"
    @testset "names the extending guides point to are public" begin
        guides = joinpath(@__DIR__, "..", "docs", "src", "tutorials")
        for file in (
                "extending.md", "extending-reference.md", "writing-interventions.md",
                "reserved-keys.md", "state-keys.md", "likelihood-compatibility.md",
                "intervention-hooks.md", "intervention-actions.md",
            )
            text = read(joinpath(guides, file), String)
            names = unique(m.captures[1] for m in eachmatch(r"EpiBranch\.([A-Za-z][A-Za-z0-9_!]*)", text))
            names = filter(n -> !endswith(n, "_"), names)
            @test !isempty(names)
            for name in names
                @test Base.ispublic(EpiBranch, Symbol(name))
            end
        end
    end
end
