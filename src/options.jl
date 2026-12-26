"""
    AbstractStoppingRule

A rule for ending a simulation. The run stops as soon as any of its rules
says so; pass them to [`simulate`](@ref) as `stopping_rules`, or use the
`max_cases`, `max_generations` and `max_time` keywords, which create the
first three of these:

- [`MaxCases`](@ref): stop once the outbreak reaches a number of cases.
- [`MaxGenerations`](@ref): stop after a number of generations.
- [`MaxTime`](@ref): stop once infections reach a time, in days.
- [`Extinction`](@ref): stop when transmission has died out. Always included,
  even when you give your own `stopping_rules`.

To write your own rule, define a new type and a method
`EpiBranch.should_stop(rule::MyRule, state::SimulationState)` (the
`EpiBranch.` prefix and the `::SimulationState` are both needed):

```julia
struct MaxChainLength <: AbstractStoppingRule
    n::Int
end
EpiBranch.should_stop(r::MaxChainLength, state::SimulationState) =
    maximum(ind.generation for ind in individuals(state); init = 0) >= r.n
```

The mass-action, network and household models run a continuous-time race
rather than stepping by generation; they poll `should_stop` after each
settled case, for any rule whose effect is not already captured by
[`time_bound`](@ref EpiBranch.time_bound) and
[`generation_bound`](@ref EpiBranch.generation_bound) alone, as
[`MaxTime`](@ref) and [`MaxGenerations`](@ref) are. A rule bounded this way
also defines [`honoured_without_should_stop`](@ref EpiBranch.honoured_without_should_stop).
The `max_cases` and `max_generations` keyword *defaults* have no effect on
these models, so a run over a large fixed population is not capped unless you
ask: give an explicit value, or a `stopping_rules` entry, to end such a run
early. The Extending EpiBranch guide has a worked example in its section on
stopping rules.
"""
abstract type AbstractStoppingRule end

# Default termination controls, named once so the public `simulate`
# signatures, the `SimOpts` constructor, and `_resolve_caps` share a
# single source of truth.
const _DEFAULT_MAX_CASES = 10_000
const _DEFAULT_MAX_GENERATIONS = 100

"""Stop when transmission has died out (no one is left who can still infect
others)."""
struct Extinction <: AbstractStoppingRule end

"""Stop once the outbreak has at least `n` cases in total."""
struct MaxCases <: AbstractStoppingRule
    n::Int
end

"""Stop once `n` generations have been simulated."""
struct MaxGenerations <: AbstractStoppingRule
    n::Int
end

"""Stop once the latest infection is at or after time `t` (days since the
start of the outbreak)."""
struct MaxTime <: AbstractStoppingRule
    t::Float64
    function MaxTime(t::Real)
        (isnan(t) || t < 0) && throw(ArgumentError("`max_time` must not be NaN or negative, got $t"))
        return new(Float64(t))
    end
end

"""
    should_stop(rule::AbstractStoppingRule, state::SimulationState) -> Bool

Whether `rule` ends the simulation at this point of the outbreak. Define a
method of this function for a new stopping rule. Default: `false`.
"""
should_stop(::AbstractStoppingRule, ::SimulationState) = false
should_stop(::Extinction, state::SimulationState) = state.extinct
should_stop(r::MaxCases, state::SimulationState) = state.cumulative_cases >= r.n
should_stop(r::MaxGenerations, state::SimulationState) = state.current_generation >= r.n
should_stop(r::MaxTime, state::SimulationState) = state.max_infection_time >= r.t

"""
    time_bound(rule::AbstractStoppingRule) -> Real

The time limit (days) a stopping rule sets, or `Inf` if it sets none (the
default). The mass-action, network and household models end the whole run at
the earliest such limit among its rules, before any candidate infection past
it is drawn. Define it alongside `should_stop` for a rule that, like
[`MaxTime`](@ref), should also end those runs.
"""
time_bound(::AbstractStoppingRule) = Inf
time_bound(r::MaxTime) = r.t

"""
    generation_bound(rule::AbstractStoppingRule) -> Int

The generation limit a stopping rule sets, or `typemax(Int)` if it sets none
(the default). The mass-action, network and household models settle cases in
time order, not generation order, so `state.current_generation` cannot be
trusted to climb monotonically as [`should_stop`](@ref) is polled; those
models instead drop a settled case's own onward proposals once its generation
reaches this bound. Define it alongside `should_stop` for a rule that, like
[`MaxGenerations`](@ref), should also cap such a run's depth.
"""
generation_bound(::AbstractStoppingRule) = typemax(Int)
generation_bound(r::MaxGenerations) = r.n

"""
    honoured_without_should_stop(rule::AbstractStoppingRule) -> Bool

Whether the mass-action, network and household models apply `rule` in full
through [`time_bound`](@ref EpiBranch.time_bound) and
[`generation_bound`](@ref EpiBranch.generation_bound) alone, with no need to
poll [`should_stop`](@ref) after each settled case. True for
[`Extinction`](@ref), [`MaxTime`](@ref) and [`MaxGenerations`](@ref). Any
other rule keeps the default `false`, and those models poll `should_stop` for
it instead — including a rule that bounds time or generation depth but also
tests something else, such as a case count, since only the bound is captured
without asking.
"""
honoured_without_should_stop(::AbstractStoppingRule) = false
honoured_without_should_stop(::Extinction) = true
honoured_without_should_stop(::MaxTime) = true
honoured_without_should_stop(::MaxGenerations) = true

"""
    SimOpts(; n_initial, initial_cases, index_types, max_cases, max_generations,
            max_time, stopping_rules, initial_times)

Settings for how a simulation starts (`n_initial` index cases, or the
`initial_cases` IDs, with `index_types` setting their types on a multi-type
model) and when it stops. [`simulate`](@ref) takes the same keywords and
builds this for you. `initial_times`, one day for each of the `initial_cases`,
infects those hosts at those times rather than at day 0, as
[`state_from_cases`](@ref) does for a model of a fixed population. Natural history, population characteristics and
interventions are set with a [`ModelSpec`](@ref).

The run stops at the first generation at which any of the
`stopping_rules` ([`AbstractStoppingRule`](@ref)) says so, and always when
transmission dies out ([`Extinction`](@ref)). `max_cases`,
`max_generations` and `max_time` (days) are shortcuts that create the
matching rules; they are ignored when `stopping_rules` is given.

```julia
SimOpts(max_cases = 500)   # [Extinction(), MaxCases(500), MaxGenerations(100)]
SimOpts(max_generations = 20, max_time = 90.0)
SimOpts(stopping_rules = [MaxCases(1000), MyCustomRule()])
```

"""
struct SimOpts
    n_initial::Int
    n_initial_given::Bool
    initial_cases::Union{Nothing, Vector{Int}}
    index_types::Union{Nothing, Vector{Int}, Distribution}
    stopping_rules::Vector{AbstractStoppingRule}
    initial_times::Union{Nothing, Vector{Float64}}
end

# Positional form without `n_initial_given`; `n_initial_given` is then false.
function SimOpts(n_initial, initial_cases, index_types, stopping_rules)
    return SimOpts(n_initial, false, initial_cases, index_types, stopping_rules, nothing)
end

function SimOpts(n_initial, n_initial_given, initial_cases, index_types, stopping_rules)
    return SimOpts(n_initial, n_initial_given, initial_cases, index_types, stopping_rules, nothing)
end

function SimOpts(;
        n_initial::Union{Int, Nothing} = nothing,
        initial_cases::Union{AbstractVector{<:Integer}, Nothing} = nothing,
        index_types::Union{AbstractVector{<:Integer}, Distribution, Nothing} = nothing,
        max_cases::Union{Int, Nothing, NoCases} = _DEFAULT_MAX_CASES,
        max_generations::Union{Int, Nothing} = _DEFAULT_MAX_GENERATIONS,
        max_time::Union{Real, Nothing} = nothing,
        stopping_rules::Union{Vector{<:AbstractStoppingRule}, Nothing} = nothing,
        initial_times::Union{AbstractVector{<:Real}, Nothing} = nothing
    )
    initial_times === nothing || (
        initial_cases !== nothing && length(initial_times) == length(initial_cases) &&
            all(t -> isfinite(t) && t >= 0, initial_times)
    ) || throw(
        ArgumentError(
            "initial_times needs initial_cases, one finite, non-negative time for each"
        )
    )
    times = initial_times === nothing ? nothing : collect(Float64, initial_times)
    initial_cases !== nothing && n_initial !== nothing &&
        throw(ArgumentError("provide either initial_cases or n_initial, not both"))
    index_types isa AbstractVector && n_initial !== nothing && throw(
        ArgumentError("provide either index_types as a vector of types or n_initial, not both")
    )
    ids = initial_cases === nothing ? nothing : collect(Int, initial_cases)
    if ids !== nothing
        all(>(0), ids) || throw(ArgumentError("initial_cases must contain positive IDs"))
        allunique(ids) || throw(ArgumentError("initial_cases must contain distinct IDs"))
    end
    types = index_types isa AbstractVector ? collect(Int, index_types) : index_types
    if types isa Vector{Int}
        !isempty(types) || throw(ArgumentError("index_types must not be empty"))
        all(>(0), types) || throw(ArgumentError("index_types must contain positive type indices"))
    end
    if ids !== nothing && types isa Vector{Int} && length(ids) != length(types)
        throw(ArgumentError("initial_cases and index_types must have the same length"))
    end
    count = if ids !== nothing
        length(ids)
    elseif types isa Vector{Int}
        length(types)
    else
        something(n_initial, 1)
    end
    if stopping_rules !== nothing
        # Extinction is always included (per its docstring) unless the user
        # supplied their own, so a custom rule set can't loop forever on an
        # outbreak that goes extinct below the cap. `collect` makes a fresh
        # vector, leaving the caller's untouched.
        rules = collect(AbstractStoppingRule, stopping_rules)
        any(r -> r isa Extinction, rules) || pushfirst!(rules, Extinction())
        return SimOpts(count, n_initial !== nothing, ids, types, rules, times)
    end
    rules = AbstractStoppingRule[Extinction()]
    max_cases isa Int && push!(rules, MaxCases(max_cases))
    max_generations !== nothing && push!(rules, MaxGenerations(max_generations))
    max_time !== nothing && push!(rules, MaxTime(Float64(max_time)))
    return SimOpts(count, n_initial !== nothing, ids, types, rules, times)
end

"""The case cap set by `opts` (`typemax(Int)` if none), used to flag
outbreaks that reached the cap before dying out."""
function _case_cap(opts::SimOpts)
    for rule in opts.stopping_rules
        rule isa MaxCases && return rule.n
    end
    return typemax(Int)
end

"""
    supports_initial_cases(model::TransmissionModel) -> Bool

Whether `simulate(model; initial_cases = ids)` can seed the named hosts. The
default is `false`, which makes [`validate_initial_cases`](@ref
EpiBranch.validate_initial_cases) refuse the keyword. A model over a fixed
population, whose hosts have stable IDs, returns `true` and seeds the chosen IDs
with [`seed_initial_cases!`](@ref EpiBranch.seed_initial_cases!).
"""
supports_initial_cases(::TransmissionModel) = false

"""
    validate_initial_cases(model::TransmissionModel, opts::SimOpts)

Called before a run starts. The default throws an `ArgumentError` when
`opts.initial_cases` is set and `supports_initial_cases(model)` is `false`. A
model that supports `initial_cases` extends this to check the IDs against its
population, usually with [`validate_initial_case_ids`](@ref
EpiBranch.validate_initial_case_ids).
"""
function validate_initial_cases(model::TransmissionModel, opts::SimOpts)
    opts.initial_cases === nothing || supports_initial_cases(model) ||
        throw(ArgumentError("$(nameof(typeof(model))) does not support initial_cases"))
    return nothing
end

"""
    _validate_index_types(model::TransmissionModel, opts::SimOpts)

Check that `opts.index_types`, if given, is usable against `model`: it needs
more than one type to mean anything, and a vector's entries must be types the
model has. A `Distribution` is left unchecked here; a draw outside `1:n_types`
is instead caught at seeding, where it occurs.
"""
function _validate_index_types(model::TransmissionModel, opts::SimOpts)
    opts.index_types === nothing && return nothing
    nt = n_types(model)
    nt > 1 || throw(
        ArgumentError("$(nameof(typeof(model))) does not support index_types (it has a single type)")
    )
    types = opts.index_types
    types isa AbstractVector || return nothing
    all(t -> 1 <= t <= nt, types) ||
        throw(ArgumentError("index_types must be in 1:$nt"))
    return nothing
end

"""
    validate_initial_case_ids(opts::SimOpts, n)

Check that every ID in `opts.initial_cases`, if given, lies in `1:n`, for a
fixed population of `n` hosts.
"""
function validate_initial_case_ids(opts::SimOpts, n)
    ids = opts.initial_cases
    ids === nothing && return nothing
    all(id -> id <= n, ids) || throw(ArgumentError("initial_cases IDs must be in 1:$n"))
    return nothing
end

"""
    seed_initial_cases!(best, members, ids)

Seed the hosts `ids` as index cases in the candidate buffer `best` of a Sellke
race: each host in `members` that is in `ids` gets candidate time `0`. `members`
lists the host IDs the race covers, in the order of `best`, so a race over part
of a population still takes IDs that refer to the whole of it.
"""
seed_initial_cases!(best, members, ids) = seed_initial_cases!(best, members, Set(ids))

function seed_initial_cases!(best, members, chosen::AbstractSet)
    for (k, id) in enumerate(members)
        id in chosen && (best[k] = 0)
    end
    return nothing
end

# Draw an external-hazard introduction time for each member not in `skip`
# (e.g. already-seeded chosen cases), keeping those landing within `[0, Tobs]`.
# An external hazard can introduce any member, so on a lazily populated model
# it realises the whole population, as it already drew the attributes of every
# member on a model built upfront.
function _seed_external!(best, members, state, extsrc, Tobs, rng, skip = ())
    for k in eachindex(members)
        members[k] in skip && continue
        t = _ext_draw(rng, extsrc, members[k], _realised!(state, members[k]))
        t <= Tobs && (best[k] = t)
    end
    return nothing
end

"""
    seed_candidates!(place_index!, best, members, state, extsrc, Tobs, rng, initial_cases)

Seed the candidate infection-time table `best` for `members`: chosen
`initial_cases` at time 0, then each remaining member from the community hazard
`extsrc` when there is one, keeping introductions within `[0, Tobs]`. With no
`initial_cases`, the hazard alone seeds the table, or `place_index!(best,
members, rng)` places the index cases at time 0 when there is no hazard either.
The placement is the only part that differs between structures. Passing it in
keeps the random stream of each structure unchanged.
"""
function seed_candidates!(
        place_index!, best, members, state, extsrc, Tobs, rng, initial_cases
    )
    if initial_cases !== nothing
        chosen = initial_cases isa AbstractSet ? initial_cases : Set(initial_cases)
        seed_initial_cases!(best, members, chosen)
        community_hazard_active(extsrc) && _seed_external!(best, members, state, extsrc, Tobs, rng, chosen)
    elseif community_hazard_active(extsrc)
        _seed_external!(best, members, state, extsrc, Tobs, rng)
    else
        place_index!(best, members, rng)
    end
    return nothing
end

"""
    check_finite_community_end(external_hazard, community_end)

Throw an `ArgumentError` when the community hazard `external_hazard` is in force
([`community_hazard_active`](@ref EpiBranch.community_hazard_active)) and
`community_end` is infinite, and return `nothing` otherwise. A community hazard over
an unbounded window would introduce everyone.
"""
function check_finite_community_end(external_hazard, community_end)
    community_hazard_active(external_hazard) && !isfinite(community_end) && throw(
        ArgumentError(
            "an external hazard needs a finite `community_end` (an unbounded window would " *
                "introduce every host); build the process with e.g. `community_end = 30.0`"
        )
    )
    return nothing
end

# Validate a constructor's `community_end` (non-negative, `Inf` allowed) and return it
# as a `Float64`.
function _check_community_end(community_end)
    value = Float64(community_end)
    (!isnan(value) && value >= 0) || throw(
        ArgumentError(
            "community_end must be a non-negative number (Inf allowed), got $community_end"
        )
    )
    return value
end

"""
    validate_community_hazard(external_hazard, n, community_end) -> (external_hazard, community_end)

What a structure's constructor does with its community hazard and window: check
that `external_hazard` covers `n` people and that `community_end` is non-negative
(`Inf` allowed), and return the hazard with each rate as a `Float64` together
with `community_end` as a `Float64`.
"""
function validate_community_hazard(external_hazard, n::Integer, community_end)
    _check_external(external_hazard, n)
    community_end_value = _check_community_end(community_end)
    return _normalise_external(external_hazard), community_end_value
end

"""
    state_pair_kernel(kernel, i, j, state, from)

The contact-interval distribution of the ordered pair (infector `i`,
susceptible `j`) from a kernel that depends on the pair: a callable for
covariate models or a [`PairKernel`](@ref). `from` is the state, as a
`Symbol`, whose time opens the infector's window (`:infection` for the infection
time itself).
"""
function state_pair_kernel(k, i, j, state, from)
    return pair_kernel(
        k, i, j, state.individuals[i].infection_time,
        _window_open(state.individuals[i], from), state
    )
end
