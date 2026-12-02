# Registrability of a satellite package: every dependency other than the root
# package must be registered in General with a version its compat admits. The
# root package is released together with the satellites, so its own
# registration is the root check's concern. Usage:
#   julia scripts/check_satellite_registrability.jl lib/EpiNetwork
using Pkg
Pkg.activate(; temp = true)
Pkg.add(; name = "RegistryInstances", version = "0.1")
using RegistryInstances, TOML
using UUIDs: UUID

const ROOT = TOML.parsefile(joinpath(@__DIR__, "..", "Project.toml"))["name"]

function check(dir)
    project = TOML.parsefile(joinpath(dir, "Project.toml"))
    compat = get(project, "compat", Dict{String, Any}())
    reg = first(filter(r -> r.name == "General", reachable_registries()))
    errors = String[]
    for kind in ("deps", "weakdeps"), (name, uuid) in get(project, kind, Dict{String, Any}())
        (name == ROOT || Pkg.Types.is_stdlib(UUID(uuid))) && continue
        entry = get(reg.pkgs, UUID(uuid), nothing)
        if entry === nothing
            push!(errors, "$name ($kind) is not registered in General")
            continue
        end
        versions = [v for (v, vi) in registry_info(entry).version_info if !vi.yanked]
        bound = get(compat, name, nothing)
        bound === nothing && continue
        spec = Pkg.Versions.semver_spec(String(bound))
        any(in(spec), versions) ||
            push!(errors, "no registered version of $name satisfies compat `$bound`")
    end
    for e in errors
        @error "$(project["name"]): $e"
    end
    return isempty(errors)
end

all(check, ARGS) || exit(1)
println("Registrable: ", join(ARGS, ", "))
