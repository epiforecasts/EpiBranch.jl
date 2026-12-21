using Aqua
using Pkg
using Runic

# These checks find the same things on every Julia version, so they run once, on
# the newest version in CI, and the oldest supported version skips them.
if VERSION >= v"1.11"
    @testset "Code quality (Aqua.jl)" begin
        Aqua.test_all(
            EpiBranch;
            piracies = false,
            deps_compat = (ignore = [:Dates, :Random],)
        )
    end

    @testset "Explicit imports" begin
        using ExplicitImports
        @test check_no_stale_explicit_imports(EpiBranch) === nothing
    end

    @testset "Code formatting" begin
        root = joinpath(@__DIR__, "..")
        unformatted = String[]
        checked = 0
        for (dir, _, files) in walkdir(root)
            # The rendered site is generated, and `.git` holds no source. The match
            # is on a path component because a checkout's own path can contain
            # `.git`.
            parts = splitpath(relpath(dir, root))
            (occursin(joinpath("docs", "build"), dir) || ".git" in parts) && continue
            for file in files
                endswith(file, ".jl") || continue
                path = joinpath(dir, file)
                source = read(path, String)
                checked += 1
                # `filemode = true` is what `Runic.main` uses, so the hook and this
                # gate agree about a file's leading and trailing newlines.
                Runic.format_string(source; filemode = true) == source ||
                    push!(unformatted, relpath(path, root))
            end
        end
        @test unformatted == String[]
        # A walk that matched nothing would otherwise pass silently.
        @test checked > 100
    end
else
    @info "Skipping the code quality checks on Julia $VERSION"
end

@testset "Count path names no new intervention" begin
    # The count path reaches interventions through the dose traits, and any
    # model it cannot reduce runs as individuals. A new intervention named in
    # these files is a case for the count path to keep in step with the race,
    # so adding one to this list should be a decision the review sees.
    allowed = Dict(
        "count_simulation.jl" => ["CapacityConstrained"],
        "campaign_doses.jl" =>
            ["CapacityConstrained", "GroupVaccination", "MassVaccination", "Scheduled"],
    )
    interventions = String[]
    for name in names(EpiBranch; all = true)
        isdefined(EpiBranch, name) || continue
        value = getfield(EpiBranch, name)
        value isa Type && value !== EpiBranch.AbstractIntervention &&
            value <: EpiBranch.AbstractIntervention && push!(interventions, String(name))
    end
    @test "MassVaccination" in interventions
    for (file, expected) in allowed
        source = read(joinpath(@__DIR__, "..", "src", "models", file), String)
        named = sort([t for t in interventions if occursin(Regex("\\b$t\\b"), source)])
        @test named == sort(expected)
    end

    # A method on one of the count path's functions extends it from any file,
    # so the method tables are read too. The dose traits are the documented
    # way in and are left out.
    # An intervention can also sit inside an argument's type, as the wrapped
    # type of a `Scheduled{<:RingVaccination}` or a member of a `Union`.
    function interventions_in!(found, p)
        if p isa TypeVar
            interventions_in!(found, p.ub)
        elseif p isa UnionAll
            interventions_in!(found, Base.unwrap_unionall(p))
        elseif p isa Union
            foreach(u -> interventions_in!(found, u), Base.uniontypes(p))
        elseif p isa DataType
            p !== EpiBranch.AbstractIntervention && p <: EpiBranch.AbstractIntervention &&
                push!(found, String(nameof(p)))
            foreach(q -> interventions_in!(found, q), p.parameters)
        end
        return found
    end
    dispatched = Set{String}()
    for name in names(EpiBranch; all = true)
        isdefined(EpiBranch, name) || continue
        f = getfield(EpiBranch, name)
        f isa Function || continue
        # Julia 1.13 also lists hidden bindings to a function, so the trait is
        # recognised by the function's own name.
        occursin(r"^(gives_group_doses|dose_)", String(nameof(f))) && continue
        ms = methods(f)
        any(m -> basename(String(m.file)) in keys(allowed), ms) || continue
        for m in ms, p in Base.unwrap_unionall(m.sig).parameters[2:end]
            interventions_in!(dispatched, p)
        end
    end
    @test sort(collect(dispatched)) == ["CapacityConstrained", "MassVaccination", "Scheduled"]
end

if VERSION >= v"1.11"
    @testset "Code linting (JET)" begin
        jet_env = joinpath(@__DIR__, "jet")
        cmd = `$(Base.julia_cmd()) --project=$jet_env $(joinpath(jet_env, "runtests.jl"))`
        exitcode = try
            run(pipeline(cmd; stdout = stdout, stderr = stderr))
            0
        catch
            1
        end
        @test exitcode == 0
    end
end
