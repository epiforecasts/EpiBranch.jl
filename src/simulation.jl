"""
    simulate(model::TransmissionModel;
             max_cases=10_000, max_generations=100, max_time=nothing,
             n_initial=nothing, initial_cases=nothing, index_types=nothing,
             stopping_rules=nothing,
             rng=Random.default_rng(), condition=nothing, max_attempts=10_000)

Simulate one outbreak and return it as a [`SimulationState`](@ref). Pass the
result to [`linelist`](@ref), [`contacts`](@ref), [`chain_statistics`](@ref)
or [`weekly_incidence`](@ref) to get tables.

`model` is a transmission model such as a [`BranchingProcess`](@ref), or a
[`ModelSpec`](@ref) that adds natural history, interventions, population
characteristics and reporting to it. A model on its own runs with none of
these. Times are in the units of the model's delays; the documentation uses
days throughout.

# Keywords
- `n_initial`: number of index cases (default 1). `0` starts with no index case.
- `max_cases`, `max_generations`, `max_time` (days): stop the run once any of
  these is reached. Set one to `nothing` to remove that limit (`NoCases()` also
  removes the case cap). The run always
  stops when transmission dies out. Every model settles cases in order of
  infection time, so a run stops at exactly `max_cases` cases (or with the
  index cases, if there are more of them), leaves out any infection after
  `max_time`, and draws no contacts for a case at generation
  `max_generations`. The last cases of a run stopped by `max_cases` or
  `max_time` have not made all their contacts, so per-case quantities such as
  offspring counts or realised generation intervals are right-truncated;
  `max_generations` alone leaves every case below the bound complete. On a
  branching process, a contact whose infection was still to be decided when
  the run stopped is left out, unless tracing or an intervention's actions
  had already reached it; it is then kept with no infection time.
- `stopping_rules`: a vector of [`AbstractStoppingRule`](@ref)s for finer
  control over when the run ends. When given, `max_cases`,
  `max_generations` and `max_time` are ignored.
- `rng`: the random number generator; pass a seeded one, such as
  `Xoshiro(42)`, for reproducible runs. Pass [`CommonRandomNumbers`](@ref)
  instead to compare scenarios on shared random numbers: two runs built from
  the same seed then share every draw until one of them changes what happens
  to a particular person or pair.
- `condition`: a range of final outbreak sizes, such as `10:1000`. The
  simulation is repeated until the total number of cases falls inside it (at
  most `max_attempts` tries), for example to leave out outbreaks that died
  out after a few cases. An error is raised if no run qualifies.
- `initial_cases`: for `HomogeneousProcess`, `NetworkProcess`, `RoutedNetwork`,
  `HouseholdProcess` and `MixingProcess` only, the IDs of the people infected
  at time zero (an empty vector is allowed). It replaces the random choice of index
  cases. Give either `initial_cases` or `n_initial`, not both; IDs outside
  the population raise an error. With an [`IntroductionHazard`](@ref), everyone else can
  still be infected from outside from time zero. Other models raise an error
  when given a vector here.
- `index_types`: for a multi-type [`BranchingProcess`](@ref) only, the types of
  the index cases, in place of the default uniform random choice among
  `1:n_types`. A vector gives each index case's type directly and sets their
  number, so `index_types = [1]` starts the outbreak with a single type-1
  case (give either `index_types` as a vector or `n_initial`, not both); a
  `Distribution` draws each of the `n_initial` index cases' types
  independently, such as `Categorical([0.9, 0.1])` for a 9:1 mix. A type
  outside `1:n_types` raises an error. A single-type model raises an error
  when given either here.

A model with a discrete generation time on whole time steps, delays on whole time steps in its
attributes and progression, and nothing about
individuals feeding back on transmission (see
[`EpiBranch.count_rule`](@ref)) runs on a count-level path when
`max_generations` is passed, there are no `stopping_rules`,
`condition` or `initial_cases`, and `max_time` is finite or
`max_cases` is set. A run with `max_cases` stops at the end of the first day
on which the total reaches it, and may hold more cases than that. A
`max_generations` is applied exactly, at a cost that grows with its value.
Leaving it out runs individuals. The result is a
[`CountSimulationState`](@ref). Its daily counts have the same distribution as
those of the individual simulation of the same model, and its people are built
when they are asked for. The exception is a vaccination campaign, whose doses a
count gives to the susceptibles each day rather than to contacts as they are
made. Any other run returns a [`SimulationState`](@ref).

The probability and delay of each step in a case's natural history are set
on the transitions in the `progression` of a [`ModelSpec`](@ref). Each takes
a constant or a function of the random number generator and the individual,
`(rng, ind) -> value`, so rates and delays can depend on age or risk group.

!!! note
    On a model over a fixed population ([`HomogeneousProcess`](@ref),
    [`MixingProcess`](@ref), `NetworkProcess`, `RoutedNetwork` and
    `HouseholdProcess`) the `max_cases` and `max_generations` keyword
    *defaults* have no effect, so a run over a large population is not capped
    unless you ask for it. A `stopping_rules` entry, or an explicit
    `max_cases` or `max_generations` (whatever its value), ends such a run.

# Examples
```julia
using EpiBranch, Distributions, Random

model = BranchingProcess(NegBin(2.5, 0.16), Gamma(2.5, 2.0))
state = simulate(model; max_cases = 500, rng = Xoshiro(1))
linelist(state)

# keep only outbreaks with between 10 and 500 cases
state = simulate(model; max_cases = 500, condition = 10:500, rng = Xoshiro(1))
```
"""
function simulate(
        model::TransmissionModel;
        n_initial::Union{Int, Nothing} = nothing,
        initial_cases::Union{AbstractVector{<:Integer}, Nothing} = nothing,
        index_types::Union{AbstractVector{<:Integer}, Distribution, Nothing} = nothing,
        max_cases::Union{Int, Nothing, NoCases, Missing} = missing,
        max_generations::Union{Int, Nothing, Missing} = missing,
        max_time::Union{Real, Nothing} = nothing,
        stopping_rules::Union{Vector{<:AbstractStoppingRule}, Nothing} = nothing,
        rng::AbstractRNG = Random.default_rng(),
        condition::Union{UnitRange{Int}, Nothing} = nothing,
        max_attempts::Int = 10_000
    )
    # A bare process is composed with no ModelSpec, so run the checks the spec
    # constructor would otherwise do (a ModelSpec routes here via its own
    # `simulate`, already validated at composition, so it never double-warns).
    validate_process_windows(model, progression(model))
    _warn_incomplete_terminal_coverage(progression(model))
    explicit_generations = max_generations !== missing
    max_cases, max_generations = _resolve_caps(model, max_cases, max_generations)
    sim_opts = _build_sim_opts(
        model, n_initial, initial_cases, index_types, max_cases, max_generations,
        max_time, stopping_rules
    )
    rule = _count_route(
        model, initial_cases, index_types, max_cases, max_generations, max_time,
        stopping_rules, condition, rng;
        explicit_generations
    )
    rule === nothing ||
        return _simulate_counts(
        model, rule, sim_opts.n_initial, max_time, max_cases, rng, max_generations,
        sim_opts.index_types
    )
    return _run_once_or_retry(
        model, sim_opts, condition, max_attempts; _layers(model)..., rng
    )
end

# Shared by both `simulate` methods (a bare process and a `ModelSpec`): run
# `simulate_once` once, or repeat it through `_retry_for_condition` when a
# `condition` is set. Pulled out so the two entry points don't each duplicate
# the retry branch.
function _run_once_or_retry(model, sim_opts, condition, max_attempts; kwargs...)
    run = () -> simulate_once(model, sim_opts; kwargs...)
    condition === nothing && return run()
    return _retry_for_condition(run, condition, max_attempts)
end

"""
    simulate(model::TransmissionModel, state::SimulationState; max_time::Real,
             rng::AbstractRNG = state.rng)

Continue `state`, a [`SimulationState`](@ref) returned by [`simulate`](@ref)
or by this method itself, up to a later `max_time`. The race underneath picks
up exactly where it stopped: every contact already decided stands, and
nothing already drawn is redrawn, so a run continued this way to `max_time`
agrees with one run straight through to it from the same seed (the one
exception is mass action with an infectious window that never closes, which
agrees in distribution rather than bit for bit). `model` supplies the
interventions, transmission risks and contact recorder again; `state` does
not hold them, so a particle filter can keep `model` once as the dynamics
and copy only `state` as the particle.

`model` may hold interventions the run did not start with, for example a
campaign decided at the pause. They are set up on the people already created
and act on contacts after the pause; contacts before it stand. An intervention
that can block contacts has the contacts still to come redrawn at the pause:
listed contacts (households, networks) from their kernel conditional on
falling after the time elapsed, mass action afresh. It is refused where a route
proposing its own contacts cannot redraw them (`resumable_route`).

`state` is mutated in place and returned. No observation model is applied:
continuation is for a caller, such as a particle filter, that evaluates the likelihood of each
step itself against its own data, rather than drawing a synthetic one.
`state` is returned unchanged if it had already reached extinction, or
stopped for a reason other than `max_time`; there is nothing left for a
later `max_time` to continue.

```julia
using EpiBranch, Distributions
model = ModelSpec(
    HomogeneousProcess(transmission_rate = 0.4, population_size = 10_000);
    progression = [Transition(:recovered; rate = 0.2, terminal = true)],
)
state = simulate(model; max_time = 20.0)
simulate(model, state; max_time = 27.0)
```
"""
function simulate(
        model::TransmissionModel, state::SimulationState; max_time::Real,
        rng::AbstractRNG = state.rng
    )
    return _continue_sellke!(
        state, rng, max_time, interventions(model), transmission_risks(model),
        recorder(model), model
    )
end

# A named tuple of `routes`, `watches`, `projections` and `transmission` where
# the transmission of the model differs from that of the paused run, else `nothing`.
function continuation_transmission(process, state, continuation)
    marker = continuation.transmission
    marker isa _StepMarker || return nothing
    return (;
        routes = continuation.rts, watches = continuation.watches,
        projections = continuation.projections, transmission = marker.transmission,
    )
end

# Shared by both `simulate` continuation methods (a bare process and a
# `ModelSpec`): resume `state`'s leftover race to `max_time`, with the
# modelling layers a continuation needs (not `attributes`, `progression` or
# `observation`, which do not reach the race again) supplied explicitly.
function _continue_sellke!(
        state::SimulationState, rng, max_time, ivs, risks, recorder_, process;
        reconcile::Bool = true, rebuild::Bool = true
    )
    continuation = state.continuation
    (continuation === nothing || !continuation.cut_by_max_time) && return state
    max_time > continuation.max_time || throw(
        ArgumentError(
            "max_time ($max_time) must be past the state's own " *
                "($(continuation.max_time)) to continue it"
        )
    )
    changed = continuation_transmission(process, state, continuation)
    routes = changed === nothing ? continuation.rts : changed.routes
    contacts = continuation.contacts
    # A mass-action route that kept no contacts starts recording them here, so
    # only the contacts drawn from the resume onwards can be traced.
    if any(_reads_contacts, ivs) && any(rt -> rt[2] isa MassAction, routes)
        routes = map(routes) do (window, route)
            (window, route isa MassAction ? _RecordedContacts(route) : route)
        end
        kept = [route for (_, route) in routes if route isa _RecordedContacts]
        contacts = (id, st) -> begin
            for r in kept
                haskey(r.kept, id) && return r.kept[id]
            end
            return ()
        end
    end
    extinct = _sellke_race!(
        state, continuation.members, rng;
        routes,
        interventions = isempty(ivs) ? () : _without_mass_campaigns(state, ivs),
        contacts, risks,
        introduction = continuation.introduction,
        introduced = continuation.introduced,
        watches = changed === nothing ? continuation.watches : changed.watches,
        projections = changed === nothing ? continuation.projections : changed.projections,
        transmission = changed === nothing ? continuation.transmission : changed.transmission,
        retransmit = changed !== nothing, rebuild, max_time,
        max_generation = continuation.max_generation,
        stopping_rules = continuation.stopping_rules, recorder = recorder_,
        resume = continuation
    )
    reconcile && return _reconcile_sellke_bookkeeping!(state, extinct)
    state.extinct = extinct
    return state
end

"""
    simulate_once(model, sim_opts; interventions, attributes, progression,
                  observation, recorder, rng)

Run a single outbreak simulation against a built [`SimOpts`](@ref), with the
modelling layers (`interventions`, `attributes`, `progression`, `observation`,
`recorder`) supplied explicitly rather than read off `model`. `simulate` reads
them off a bare process, or off a [`ModelSpec`](@ref), and wraps this in a
retry loop when a `condition` is given; this method itself takes no
`condition`.

The built-in models run on the continuous-time race and each define a method,
reading the layers off the arguments and deriving any window state they need
(the infectious window's `from`, say, via [`infectious_from`](@ref)) from the
composed `progression`. The default method runs a model written against
[`contacts_of`](@ref) or [`generate_offspring`](@ref) on the same race.
"""
function simulate_once(
        model::TransmissionModel, sim_opts::SimOpts;
        interventions, attributes, progression, observation, recorder, rng
    )
    layers = (; interventions, attributes, progression, observation, recorder, rng)
    _has_own_method(contacts_of, typeof(model), TransmissionModel) &&
        return _simulate_contacts_of(model, sim_opts; layers...)
    return _simulate_generated(model, sim_opts; layers...)
end

"""
    simulate(model, n::Int; parallel=false, kwargs...)

Simulate `n` independent outbreaks from the same model and return them as a
vector of [`SimulationState`](@ref)s, or of [`CountSimulationState`](@ref)s
when the model qualifies for the count-level path, as for the single-outbreak
method. It takes the same stopping keywords
(`max_cases`, `max_generations`, `max_time`, `stopping_rules`), `n_initial`,
`initial_cases`, `index_types` and `rng` as the single-outbreak method;
`condition` is not available here. The usual next step is
[`containment_probability`](@ref), the share of these outbreaks that died out;
`containment_probability(model, n)` gives it directly, without keeping the
outbreaks.

With `parallel = true` the runs are spread over the CPU threads Julia was
started with (for example `julia --threads 4`). The results are reproducible
for a given seeded `rng`. When Julia has more than one thread, they are not
the same outbreaks as with `parallel = false`. Outbreaks are handed to threads
one at a time. A few large ones do not leave the other threads idle. Much of
the remaining cost is garbage collection, which pauses every thread; starting
Julia with extra collector threads (for example `julia --threads 6
--gcthreads 6,1`) reduces it.

# Examples
```julia
using EpiBranch, Distributions, Random

model = BranchingProcess(NegBin(2.5, 0.16), Gamma(2.5, 2.0))
states = simulate(model, 1000; max_cases = 5000, rng = Xoshiro(1))
containment_probability(states; max_cases = 5000).proportion
```
"""
simulate(model::TransmissionModel, n::Int; kwargs...) =
    _simulate_each(identity, SimulationState, model, n; kwargs...)

# `simulate(model, n)`, with `each` applied to every run as it finishes and only
# its result (of type `T`) kept, so a summary over `n` runs holds one
# `SimulationState` at a time (one per thread with `parallel`).
function _simulate_each(
        each, ::Type{T}, model::TransmissionModel, n::Int;
        n_initial::Union{Int, Nothing} = nothing,
        initial_cases::Union{AbstractVector{<:Integer}, Nothing} = nothing,
        index_types::Union{AbstractVector{<:Integer}, Distribution, Nothing} = nothing,
        max_cases::Union{Int, Nothing, NoCases, Missing} = missing,
        max_generations::Union{Int, Nothing, Missing} = missing,
        max_time::Union{Real, Nothing} = nothing,
        stopping_rules::Union{Vector{<:AbstractStoppingRule}, Nothing} = nothing,
        rng::AbstractRNG = Random.default_rng(),
        parallel::Bool = false
    ) where {T}
    validate_process_windows(model, progression(model))
    _warn_incomplete_terminal_coverage(progression(model))
    explicit_generations = max_generations !== missing
    max_cases, max_generations = _resolve_caps(model, max_cases, max_generations)
    sim_opts = _build_sim_opts(
        model, n_initial, initial_cases, index_types, max_cases, max_generations,
        max_time, stopping_rules
    )
    rule = _count_route(
        model, initial_cases, index_types, max_cases, max_generations, max_time,
        stopping_rules, nothing, rng;
        explicit_generations
    )
    rule === nothing || return _simulate_n_counts(
        each, T, model, rule, n, sim_opts.n_initial, max_time, max_cases, rng, parallel,
        max_generations, sim_opts.index_types
    )
    return _simulate_n(each, T, model, n, sim_opts; _layers(model)..., rng, parallel)
end

# The count-level path of `_simulate_each`, for a model or a spec.
function _simulate_n_counts(
        each, ::Type{T}, model, rule, n, n_initial, max_time, max_cases, rng, parallel,
        max_generations, index_types
    ) where {T}
    run(rng) = each(
        _simulate_counts(
            model, rule, n_initial, max_time, max_cases, rng, max_generations, index_types
        )
    )
    R = T === SimulationState ? CountSimulationState : T
    parallel && Threads.nthreads() > 1 && return _simulate_n_threaded(run, R, n, rng)
    return [run(rng) for _ in 1:n]
end

_simulate_n(model::TransmissionModel, n::Int, sim_opts::SimOpts; kwargs...) =
    _simulate_n(identity, SimulationState, model, n, sim_opts; kwargs...)

function _simulate_n(
        each, ::Type{T}, model::TransmissionModel, n::Int, sim_opts::SimOpts;
        interventions, attributes, progression, observation, recorder, rng,
        parallel::Bool = false
    ) where {T}
    run(rng) = each(
        simulate_once(
            model, sim_opts; interventions, attributes, progression,
            observation, recorder, rng
        )
    )
    if parallel && Threads.nthreads() > 1
        return _simulate_n_threaded(run, T, n, rng)
    else
        return [run(_replicate_rng(rng, i)) for i in 1:n]
    end
end
# Separate from the `nthreads() > 1` check so that it can be tested on a single
# thread.
function _simulate_n_threaded(run, ::Type{T}, n::Int, rng) where {T}
    seeds = [_replicate_seed(rng, i) for i in 1:n]
    results = Vector{T}(undef, n)
    # Outbreak sizes are heavy-tailed. An even split of `1:n` would leave
    # threads idle while one works through the large outbreaks. Each task
    # instead takes the next outbreak from a shared counter. Seeds are indexed
    # by outbreak, giving the same results whichever thread runs it.
    next_index = Threads.Atomic{Int}(1)
    tasks = map(1:min(Threads.nthreads(), n)) do _
        Threads.@spawn begin
            while true
                i = Threads.atomic_add!(next_index, 1)
                i > n && break
                results[i] = run(_seeded_replicate(rng, seeds[i]))
            end
        end
    end
    foreach(wait, tasks)
    return results
end

# ── Shared helpers for the race's models ─────────────────────────────
# The race writes each case's state directly, so the outbreak's aggregate
# bookkeeping is reconciled from it afterwards, which the public `sellke_race!`
# wrapper does through `_reconcile_sellke_bookkeeping!` below.

"""
    honours_termination_controls(model::TransmissionModel) -> Bool

Whether a model's simulation applies the `max_cases` and `max_generations`
keyword *defaults* out of the box. The default is `true`, as for a branching
process. A model over a fixed population returns `false`, so a run over a large
population keeps going to extinction or `max_time` unless a cap is asked for
explicitly: a cap passed as a keyword, whatever its value (including one equal
to the default), or set through `stopping_rules` is applied either way. A subtype of [`FixedPopulationProcess`](@ref
EpiBranch.FixedPopulationProcess) has `false` already.
"""
honours_termination_controls(::TransmissionModel) = true

# The time at which a structure-driven run ends: the earliest `time_bound`
# among the stopping rules, or `Inf`.
function _max_time(sim_opts)
    return minimum(time_bound(r) for r in sim_opts.stopping_rules; init = Inf)
end

# The generation beyond which a structure-driven run drops a settled case's
# own proposals: the smallest `generation_bound` among the stopping rules, or
# `typemax(Int)`.
function _max_generation(sim_opts)
    return minimum(
        generation_bound(r) for r in sim_opts.stopping_rules; init = typemax(Int)
    )
end

# The stopping rules a structure-driven race must poll `should_stop` for
# after each settled case: those not already fully captured by `time_bound`
# and `generation_bound` alone.
_poll_rules(sim_opts) = filter(!honoured_without_should_stop, sim_opts.stopping_rules)

function _n_runs(n_runs, n_sim, caller)
    n_sim === nothing && return n_runs
    Base.depwarn("`n_sim` is deprecated, use `n_runs`.", caller; force = true)
    return n_sim
end

# `missing` becomes the package default on a model that honours the defaults and
# no cap on one that does not; an explicit value is kept.
function _resolve_caps(model, max_cases, max_generations)
    honours = honours_termination_controls(model)
    default(x, d) = x === missing ? (honours ? d : nothing) : x isa NoCases ? nothing : x
    return default(max_cases, _DEFAULT_MAX_CASES),
        default(max_generations, _DEFAULT_MAX_GENERATIONS)
end

# The five layer keywords of `simulate_once` and `_simulate_n`, read from a
# process or a `ModelSpec` through the shared accessors.
_layers(model) = (
    interventions = interventions(model), attributes = attributes(model),
    progression = progression(model), observation = observation(model),
    recorder = recorder(model),
)

# Builds the `SimOpts` from the termination keywords for every caller that
# simulates (a bare process or a `ModelSpec`, one outbreak or `n`, and the
# likelihood paths) and checks the seeding options against `model`.
function _build_sim_opts(
        model, n_initial, initial_cases, index_types, max_cases, max_generations,
        max_time, stopping_rules
    )
    sim_opts = SimOpts(;
        n_initial, initial_cases, index_types, max_cases, max_generations, max_time,
        stopping_rules
    )
    validate_initial_cases(model, sim_opts)
    _validate_index_types(model, sim_opts)
    return sim_opts
end

"""
    _retry_for_condition(run, condition, max_attempts)

Call `run()` (one simulation) until its `cumulative_cases` fall in `condition`,
up to `max_attempts` times; error if none does.
"""
function _retry_for_condition(run, condition, max_attempts)
    for _ in 1:max_attempts
        state = run()
        state.cumulative_cases in condition && return state
    end
    throw(
        ErrorException(
            "No simulation produced an outbreak of size $condition within $max_attempts attempts"
        )
    )
end

"""
    _reconcile_sellke_bookkeeping!(state, extinct) -> state

Set `cumulative_cases`, `max_infection_time` and `current_generation` (the
latest generation reached) from the per-individual state a
continuous-time (Sellke) loop writes directly, and `extinct` to the given
`extinct`. `extinct` is whether the Sellke loop(s) that built `state` ran
until no candidate infection remained, rather than being cut off at
`max_time` with candidates still pending.
"""
function _reconcile_sellke_bookkeeping!(state::SimulationState, extinct::Bool)
    cases = 0
    max_time = 0.0
    max_generation = 0
    fill!(state.group_cases, 0)
    for ind in _people_to_read(state.individuals)
        get(ind.state, :infected, false) || continue
        cases += 1
        isempty(state.group_cases) || (state.group_cases[individual_type(ind)] += 1)
        max_time = max(max_time, ind.infection_time)
        max_generation = max(max_generation, ind.generation)
    end
    state.cumulative_cases = cases
    state.max_infection_time = max_time
    state.current_generation = max_generation
    state.extinct = extinct
    return state
end

"""
    contacts_of(model, node, state) -> iterable of (contact, infection_time)

The people the case `node` exposes, each with the time they would be infected,
as `(contact, infection_time)` pairs. The simulation asks once for each case,
when the case's infection is decided.

Only needed when writing a new transmission model that spreads over a fixed
set of people, such as a contact network (the case's network neighbours) or
households (the other household members). A contact may also be a new person,
created with [`make_contact!`](@ref). Someone exposed by several cases is
infected at most once, at the time of the earliest exposure that transmits; an
exposure that is blocked, by an intervention or by the contact's
susceptibility, is not tried again later. A ring of contact tracing reaches the
contacts of a traced person who has not settled only if the model declares
[`reads_settled_state`](@ref EpiBranch.reads_settled_state)`(::YourModel) = false`.

Models in which every contact is a new person, such as a branching process,
define [`generate_offspring`](@ref) instead. In both cases the simulation
applies interventions, natural history and the infection decision itself.
"""
function contacts_of(model::TransmissionModel, parent, state::SimulationState)
    throw(
        ArgumentError(
            "$(typeof(model)) defines no contacts_of method. A structure-driven " *
                "model must implement contacts_of(model, parent, state) returning " *
                "(contact, infection_time) pairs; see `NetworkProcess` for a " *
                "worked example."
        )
    )
end

"""
    model_generation_time(model)

The generation time a model written against [`generate_offspring`](@ref) uses
to time each case's contacts. Returns the model's
`generation_time` field. A new model that times its contacts another way (for
example with a separate delay per transmission route) defines this function
for its own type instead of having a `generation_time` field.
"""
model_generation_time(model::TransmissionModel) = model.generation_time

# Whether an offspring draw has at least one contact to time: a count
# (single-type) or a count per type (multi-type).
_has_contacts(n::Int) = n > 0
_has_contacts(counts::Vector{Int}) = any(>(0), counts)

# Wraps the per-contact offset an `OffspringTimes` already gives, letting
# `offspring_route.jl` pass it here in place of a kernel without
# `_draw_contact!` branching on where the offset came from. It is kept
# distinct from a bare `Real` because a kernel that mistakenly returns a
# number (one must return something `rand` draws from, such as a
# `Distribution`) should still raise a `MethodError`
# instead of being silently treated as a fixed offset.
struct _FixedOffset{T <: Real}
    offset::T
end

# A contact's infection time is the window's `from`-state time plus a draw
# from its kernel (the contact interval measured from `from`), or the time
# an `OffspringTimes` already gave.
_window_infection_time(::NoGenerationTime, from_t::Real, rng) = from_t
_window_infection_time(offset::_FixedOffset, from_t::Real, rng) = from_t + offset.offset
function _window_infection_time(kernel::Distribution, from_t::Real, rng)
    return from_t + rand(rng, kernel)
end

# Tag a contact with its window's `until` states so `WindowCensor` can
# block it after the infector is removed. Skipped for windows with no
# `until` (the default), so single-window models write no extra state.
_tag_window!(contact, until::Tuple{}) = nothing
_tag_window!(contact, until) = (contact.state[:censor_until] = until; nothing)

_is_builtin_tracer(iv::_Tracing) = true
_is_builtin_tracer(iv::InterventionWrapper) = _is_builtin_tracer(wrapped_intervention(iv))
_is_builtin_tracer(iv) = false

# Offer `case`'s own infector to interventions tracing backward, as the sole
# contact in `trace_contacts!`'s usual four-argument form. An index case or a
# community introduction has no infector to offer. The race calls it once a
# case is settled. It returns the infector when tracing has just isolated it or
# moved its isolation earlier, and `nothing` otherwise.
function _trace_source!(
        state::SimulationState, case, interventions,
        tracing_source = any(traces_source, interventions)
    )
    tracing_source || return nothing
    1 <= case.parent_id <= length(individuals(state)) || return nothing
    infector = individuals(state)[case.parent_id]
    contacts = (infector,)
    was_isolated = is_isolated(infector)
    isolated_from = _recorded_isolation_time(infector)
    removed = false
    _each(interventions) do intervention
        if traces_source(intervention)
            trace_contacts!(intervention, state, case, contacts)
            # A built-in tracer can skip the infector, so for it the removal
            # is read from the state. Any other intervention answers through
            # the trait.
            removed |= removes_source(intervention) &&
                (!_is_builtin_tracer(intervention) || is_isolated(infector))
        end
        return nothing
    end
    # The infector settled before `case` was infected, so its interventions
    # were resolved without this trace.
    _each(interventions) do intervention
        on_late_trace!(intervention, infector, state)
        return nothing
    end
    # `FlagOnly` moves an isolation without removing, so compare the times.
    moved = _recorded_isolation_time(infector) < isolated_from
    return moved || (!was_isolated && removed) ? infector : nothing
end

"""
    _settle_case!(state, case, interventions, count)

Run the hooks that settle one case on the continuous-time race, once its
infection time is fixed and before it transmits: its clinical transitions
([`resolve_transitions!`](@ref)), then each intervention's
[`resolve_individual!`](@ref), with the state at the case as
[`_at_case!`](@ref) sets it.
"""
function _settle_case!(state::SimulationState, case, interventions, count)
    _at_case!(state, case, count)
    _resolve_transitions!(state, case, state.transitions)
    _resolve_interventions!(state, case, interventions)
    return nothing
end

# The race's own call. It passes the transitions as the `Tuple` taken once from
# `state.transitions`, which lets the hooks of each step be resolved at compile
# time.
function _settle_case!(state::SimulationState, case, interventions, transitions, count)
    _at_case!(state, case, count)
    _resolve_transitions!(state, case, transitions)
    _resolve_interventions!(state, case, interventions)
    return nothing
end

# Set the groups' counts to those of `cases`, the people counted so far.
function _reset_group_cases!(state::SimulationState, cases)
    isempty(state.group_cases) && return nothing
    fill!(state.group_cases, 0)
    for ind in cases
        state.group_cases[individual_type(ind)] += 1
    end
    return nothing
end

# A case that raises the count is a new person, counted in its own group; a
# reinfection leaves the count, and so the groups', unchanged.
function _count_case!(state::SimulationState, case, count)
    isempty(state.group_cases) && return nothing
    count > state.cumulative_cases && (state.group_cases[individual_type(case)] += 1)
    return nothing
end

"""
    _at_case!(state, case, count)

Set the state a case's settling hooks read: the clock
(`state.max_infection_time`) at the case's infection time,
`state.cumulative_cases` to `count` and `state.current_generation` to the case's
generation.
"""
function _at_case!(state::SimulationState, case, count)
    state.max_infection_time = case.infection_time
    _count_case!(state, case, count)
    state.cumulative_cases = count
    state.current_generation = case.generation
    return nothing
end

# Call `initialise_individual!` for a new individual on each intervention.
function _initialise!(interventions, ind, state)
    _each(interventions) do intervention
        initialise_individual!(intervention, ind, state)
        return nothing
    end
    return nothing
end

function _resolve_interventions!(state::SimulationState, case, interventions)
    # A reinfection (`case.episodes` already holds the earlier one, closed
    # before this call) gets a fresh `initialise_episode!` first. That keeps
    # per-episode draws such as `Isolation`'s `:test_positive` specific to the
    # new episode, while a quarantine standing on the person stays.
    _has_episodes(case) && _each(interventions) do intervention
        initialise_episode!(intervention, case, state)
        return nothing
    end
    _each(interventions) do intervention
        resolve_individual!(intervention, case, state)
        return nothing
    end
    return nothing
end

# Call `f` on each element in order. A `Tuple` is walked by recursion, so each
# call is resolved when the method is compiled; a loop over a heterogeneous
# tuple, like one over a `Vector` of an abstract element type, dispatches at
# run time and boxes its arguments. The engine takes a `Tuple` of the
# progression and of the interventions once per run and walks it with this.
@inline _each(f::F, ::Tuple{}) where {F} = nothing
@inline function _each(f::F, items::Tuple) where {F}
    f(first(items))
    return _each(f, Base.tail(items))
end
function _each(f::F, items) where {F}
    for item in items
        f(item)
    end
    return nothing
end

# ── Internal helpers ───────────────────────────────────────────────

# Discard an abort that the resolved infection does not bear out: the
# individual escaped infection, or its infection started at or after the abort
# and so is a later infection the abort never ended. The onset the abort
# suppressed comes back. Without this, an abort recorded on a pre-created node
# that escapes one exposure would end the infection it gets in a later
# generation.
function _drop_stale_abort!(ind::Individual)
    _infection_aborted(ind) || return nothing
    is_infected(ind) && ind.infection_time < infection_aborted_time(ind) &&
        return nothing
    delete!(ind.state, :infection_aborted_time)
    _set_onset_from_incubation!(ind)
    return nothing
end

# ── Population-building helpers for a model's `initialise_state` ──────
# A model defines `initialise_state` to set up its starting population.
# These three helpers carry the shared boilerplate so a model never
# touches the `SimulationState` constructor or the engine's bookkeeping
# fields directly: `new_state` opens an empty state, `add_individuals!`
# builds its members, `seed!` infects the index cases.

# The real element type carrying timing and hazard values through a run, read
# from the model's timing parameters. Float64 unless the model was built with a
# dual (or other Real) parameter type — e.g. under ForwardDiff — in which case
# the whole simulation carries that type so gradients flow through the timing.
_time_type(::TransmissionModel) = Float64
_kernel_time_type(k::Distribution) = _time_of_type(float(Distributions.partype(k)))
_kernel_time_type(k::AbstractVector) = mapreduce(_kernel_time_type, promote_type, k; init = Float64)
_kernel_time_type(::Any) = Float64
function _time_type(m::BranchingProcess)
    return mapreduce(
        w -> _kernel_time_type(w.kernel), promote_type, m.infectiousness;
        init = Float64
    )
end

_param_time_type(x::Real) = typeof(float(x))
_param_time_type(d::Distribution) = _param_time_type(Distributions.params(d))
# `Dirac` defines no `params`.
_param_time_type(d::Distributions.Dirac) = _param_time_type(d.value)
_param_time_type(x::Union{Tuple, AbstractArray}) = mapreduce(_param_time_type, promote_type, x; init = Float64)
function _param_time_type(
        x::Union{
            AbstractIntervention, TraceRate, TraceAction, TraceEligibility,
            IsolationTrigger, IsolationEligibility,
        }
    )
    # Unrolled over the fields so the types are known at compile time. The
    # default `initialise_state` runs this for every simulation.
    return reduce(
        promote_type,
        ntuple(i -> _param_time_type(getfield(x, i)), Val(fieldcount(typeof(x))));
        init = Float64
    )
end
_param_time_type(::Any) = Float64

"""
    new_state(model, transitions, attributes, rng; interventions = ()) -> SimulationState

An empty outbreak for `model`, before anyone exists or is infected: a
[`SimulationState`](@ref) at generation 0 holding the model's population
size, the population characteristics (`attributes`) and the natural-history
`transitions`. Used when writing a new transmission model: its
`initialise_state` starts from this and adds people with
[`add_individuals!`](@ref) and index cases with [`seed!`](@ref). The number type
of the state is promoted to match the parameters of `interventions`.
"""
function new_state(
        model::TransmissionModel, transitions, attributes,
        rng::AbstractRNG; interventions = ()
    )
    T = promote_type(_time_type(model), _param_time_type(interventions))
    return SimulationState(
        Individual{T}[], Int[], 0, rng, 0, false,
        population(model), zero(T), _fresh_attributes(attributes),
        _progvec(transitions)
    )
end

"""
    add_individuals!(state, n, interventions; n_types = 1, setup = (ind, i) -> nothing,
                     infection_time = NaN, types = nothing)

Add `n` people to the outbreak's population and return them. Used by a new
transmission model's `initialise_state` to build its population.

Each person starts with the given `infection_time`: `NaN` by default, since
nobody is infected yet. [`seed!`](@ref) sets the index cases' infection time,
and the model sets everyone else's if they are infected later. Pass
`infection_time = 0` when everyone added is an index case, so that population
characteristics drawn at creation see the time of their infection.

For each person, a type is drawn first for multi-type models, then the
population characteristics are drawn, then `setup(ind, i)` runs (to record
model-specific information such as a network node or household id), and
finally each intervention sets up its own information on that person. By
default each person's type is drawn uniformly from `1:n_types`; pass `types`
(a vector giving the `i`-th person's type, or a `Distribution` to draw each
one from independently) to choose otherwise, as [`simulate`](@ref)'s
`index_types` does for the index cases.
"""
function add_individuals!(
        state::SimulationState, n::Integer, interventions;
        n_types::Integer = 1, setup = (ind, i) -> nothing, infection_time::Real = NaN,
        types = nothing, assign = _NoAssignment()
    )
    _check_group_budgets(interventions, state.population)
    base = length(individuals(state))
    added = eltype(individuals(state))[]
    for i in 1:n
        type_idx = n_types > 1 ? _draw_type(state.rng, types, i, n_types) : NoTypeLabels()
        ind = _create_individual(
            state, 0, base + i, base + i, infection_time; type_idx,
            prepare = ind -> _prepare!(assign, ind, i)
        )
        _verify(assign, ind, i)
        setup(ind, i)
        _initialise!(interventions, ind, state)
        push!(individuals(state), ind)
        push!(added, ind)
    end
    return added
end

"""
    lazily_populate!(state, n, interventions; setup = (ind, i) -> nothing) -> state

Set `state` up for `n` people none of which exist yet, in place of
[`add_individuals!`](@ref). Used by a transmission model with a population that is
large relative to the outbreaks it simulates, such as `NetworkProcess` or
`RoutedNetwork`, so that a run costs in proportion to the people the
outbreak reaches rather than to the size of the population. Every slot in
`individuals(state)` starts out pointing to one placeholder, shared by every
slot and never mutated: it reads as never infected (`is_infected` false),
untouched by any intervention, with susceptibility and infectiousness at
their neutral value of 1. The simulation replaces it with a real person, drawing
their population characteristics from the per-person streams [`stream`](@ref)
gives every other draw, the first time it proposes that node an infection or
an intervention reaches it; `setup` and `interventions` are applied then,
exactly as `add_individuals!` applies them at creation. [`realise!`](@ref)
creates everyone still unrealised once a run has finished.
"""
function lazily_populate!(
        state::SimulationState, n::Integer, interventions;
        setup = (ind, i) -> nothing
    )
    _check_group_budgets(interventions, state.population)
    T = _timetype(state)
    s = IndividualState{T}()
    s[:infected] = false
    placeholder = Individual{T}(
        0, 0, 0, 0, T(NaN), one(T), one(T), Int[], s, nothing
    )
    state.lazy = _LazyPopulation(placeholder, interventions, setup)
    resize!(individuals(state), n)
    fill!(individuals(state), placeholder)
    return state
end

# The individual at `id`, replacing it first if `state` is a lazily
# populated model's and `id` has not been touched before. A model built
# upfront (`state.lazy === nothing`) never stores the placeholder, so this
# is one pointer comparison for every model but the lazily populated ones.
@inline function _realised!(state::SimulationState, id::Int)
    ind = @inbounds individuals(state)[id]
    lazy = state.lazy
    (lazy === nothing || ind !== lazy.placeholder) && return ind
    return _realise!(state, lazy, id)
end

function _realise!(state::SimulationState, lazy::_LazyPopulation, id::Int)
    ind = _create_individual(state, 0, id, id, NaN)
    lazy.setup(ind, id)
    _initialise!(lazy.interventions, ind, state)
    individuals(state)[id] = ind
    return ind
end

"""
    realise!(state::SimulationState, id::Int) -> Individual

The person `id`, created first if `state` belongs to a lazily populated model
(`NetworkProcess`, `RoutedNetwork`) and the outbreak has not yet reached them.
`individuals(state)[id]` holds a placeholder with `susceptibility` and
`infectiousness` of 1 for anyone not yet created.
"""
realise!(state::SimulationState, id::Int) = _realised!(state, id)

"""
    realise!(state::SimulationState) -> state

Create every person a lazily populated model (`NetworkProcess`,
`RoutedNetwork`) did not need during the run, drawing each one's population
characteristics from the same per-person streams the run itself drew from
(see [`CommonRandomNumbers`](@ref)): under common random numbers, a person's
attributes are then the same whether the outbreak reached them or `realise!`
created them afterwards. A no-op for a model with a population that is built
upfront, which is every model but these two.

Call this when you need the characteristics of people the outbreak never
reached, such as comparing susceptibility across the whole population rather
than just the cases. Without it, `linelist(state; infected_only = false)`
and anything else that reads every person in `individuals(state)` sees an
unrealised person as never infected, with no population characteristics
drawn and susceptibility and infectiousness both at their neutral value of
1.
"""
function realise!(state::SimulationState)
    lazy = state.lazy
    lazy === nothing && return state
    for id in eachindex(individuals(state))
        _realised!(state, id)
    end
    return state
end

"""The `i`-th person's type, out of `n_types`: uniform at random by default,
the `i`-th entry of `types` when it is a vector, or an independent draw from
`types` when it is a `Distribution` (checked against `1:n_types` and for
integrality, since a `Distribution`'s support cannot be checked upfront in
general)."""
_draw_type(rng, ::Nothing, i, n_types) = rand(rng, 1:n_types)
_draw_type(rng, types::AbstractVector, i, n_types) = types[i]
function _draw_type(rng, types::Distribution, i, n_types)
    t = rand(rng, types)
    isinteger(t) || throw(ArgumentError("drew non-integer type $t"))
    1 <= t <= n_types || throw(
        ArgumentError("drew type $t, which is outside 1:$n_types")
    )
    return Int(t)
end

"""
    seed!(state, ids, interventions, transitions) -> state

Make the people with the given `ids` the index cases of the outbreak,
infected at time 0. Used by a new transmission model's `initialise_state`
after [`add_individuals!`](@ref).

It sets their infection time to 0, marks them infected, sets their symptom
onset from any incubation period, and sets the outbreak's case count and list
of infectious cases. It also checks, on the first index case, that the
information the interventions and natural history need is present, so a
missing population characteristic gives a clear error.
"""
function seed!(state::SimulationState, ids, interventions, transitions)
    T = _timetype(state)
    for id in ids
        ind = individuals(state)[id]
        ind.infection_time = zero(T)
        ind.state[:infected] = true
        _set_onset_from_incubation!(ind)
    end
    if !isempty(ids)
        first_ind = individuals(state)[first(ids)]
        # Building the probe costs a copy of the case's state on every outbreak,
        # so it is built only if a transition has a field to check, or an
        # intervention reads a field missing from the case that a transition
        # could write (`Isolation` reads the keys of `Testing`).
        lacking = _first_lacking_field(first_ind, interventions)
        if !isempty(transitions) &&
                (lacking !== nothing || any(t -> !isempty(required_fields(t)), transitions))
            probe = _transition_probe(first_ind, transitions, state)
            _validate_required_fields(probe, interventions)
            _validate_required_fields(probe, transitions)
        elseif lacking !== nothing
            _throw_lacking_field(lacking...)
        end
    end
    state.cumulative_cases = length(ids)
    _reset_group_cases!(state, (individuals(state)[id] for id in ids))
    state.active_ids = collect(ids)
    state.extinct = isempty(ids)
    return state
end

# A throwaway individual that holds the first seed case's attribute-derived
# state plus every transition's own `initialise_individual!` keys. A `from`
# anchored on another transition's output is not yet written on any real
# individual at seed time, because the transitions themselves haven't run
# yet. `_validate_required_fields` is checked against this probe instead,
# which makes every step's own keys visible without running any step for
# real.
function _transition_probe(first_ind, transitions, state)
    probe = Individual(;
        id = first_ind.id, infection_time = first_ind.infection_time,
        state = copy(first_ind.state)
    )
    for transition in transitions
        initialise_individual!(transition, probe, state)
    end
    return probe
end

# A model that cannot deplete a population correctly overrides this to refuse one.
_check_population(::TransmissionModel) = nothing

"""
    initialise_state(model, sim_opts, interventions, transitions, attributes, rng) -> SimulationState

Set up the outbreak at time 0, before any transmission: the population and
its index cases, as a [`SimulationState`](@ref). The default, used by
branching processes, creates `sim_opts.n_initial` index cases. A model with a
fixed population that is used up as people are infected (a network,
households) defines its own method, usually by building the population with
[`new_state`](@ref) and [`add_individuals!`](@ref) and infecting the index
cases with [`seed!`](@ref).
"""
function initialise_state(
        model::TransmissionModel, sim_opts::SimOpts,
        interventions, transitions, attributes, rng::AbstractRNG
    )
    _check_population(model)
    state = new_state(model, transitions, attributes, rng)
    # Every individual created here is an index case, so attributes that read
    # the infection time at creation must see the time of 0 they are seeded at.
    add_individuals!(
        state, sim_opts.n_initial, interventions;
        n_types = n_types(model), infection_time = 0, types = sim_opts.index_types
    )
    seed!(state, 1:(sim_opts.n_initial), interventions, transitions)
    for id in 1:(sim_opts.n_initial)
        # The seeds are already counted as cases, so leave out this one.
        susceptible_fraction(state, individuals(state)[id], -1) > 0 || throw(
            ArgumentError("initial cases cannot exceed the susceptible population of any type")
        )
    end
    for t in _import_times(model, sim_opts, rng)
        ind = only(
            add_individuals!(
                state, 1, interventions; n_types = n_types(model), infection_time = t
            )
        )
        ind.state[:infection_route] = :arrival
    end
    return state
end

# The rules a run has by default are tested for by type so their calls compile
# statically; any other rule goes through dispatch as usual. Asked once per
# generation, so on many small outbreaks a dynamic call here is a visible
# share of the run.
@inline function _should_stop(rule, state)
    rule isa Extinction && return should_stop(rule, state)
    rule isa MaxCases && return should_stop(rule, state)
    rule isa MaxGenerations && return should_stop(rule, state)
    return should_stop(rule, state)
end

"""
    susceptible_fraction(state::SimulationState, extra_infected::Int = 0) -> Float64
    susceptible_fraction(state::SimulationState, ind::Individual, extra_infected::Int = 0) -> Float64

Share of the population still susceptible at this point of the outbreak:
`1.0` when the population is unbounded (no [`Population`](@ref)), otherwise one
minus the share already infected. With a person `ind`, the share of that
person's own group: a population of several groups is depleted group by group,
and a case in one leaves the others' susceptibles untouched. Without one, the
share of the whole population. `extra_infected` counts people infected in the
current generation who are not yet in the case count.

For extension authors: a package can add its own kind of structured
population by defining a new type for the model's `population` and methods of
this function for it.
"""
function susceptible_fraction(
        state::SimulationState{<:Any, <:Any, NoPopulation},
        extra_infected::Int = 0
    )
    return 1.0
end

function susceptible_fraction(
        state::SimulationState{<:Any, <:Any, SinglePopulation},
        extra_infected::Int = 0
    )
    return _fraction(
        state.population.size, state.population.immune + state.cumulative_cases + extra_infected
    )
end

function susceptible_fraction(
        state::SimulationState{<:Any, <:Any, <:GroupedPopulation},
        extra_infected::Int = 0
    )
    return _fraction(
        sum(state.population.sizes),
        sum(state.population.immune) + state.cumulative_cases + extra_infected
    )
end

function susceptible_fraction(
        state::SimulationState, ind::Individual, extra_infected::Int = 0
    )
    return _group_fraction(state.population, state, ind, extra_infected)
end

function _group_fraction(::Any, state, ind, extra_infected)
    return susceptible_fraction(state, extra_infected)
end
function _group_fraction(population::GroupedPopulation, state, ind, extra_infected)
    g = individual_type(ind)
    return _fraction(
        population.sizes[g], population.immune[g] + state.group_cases[g] + extra_infected
    )
end

function _fraction(size::Int, infected::Int)
    n_susceptible = size - infected
    n_susceptible <= 0 && return 0.0
    return n_susceptible / size
end

"""Create a new person, give them their type (if any) and draw their
population characteristics. They start as not infected; only the infection
decision later in the generation marks them infected. Interventions set up
their information on the person later in the generation, so creating a
contact (in `make_contact!` or a model's [`contacts_of`](@ref)) involves no
intervention.

`type_idx` is set before the population characteristics are drawn, so an
attributes function sees each person's actual type rather than the type-1
default every new `IndividualState` starts with.
"""
function _create_individual(
        state::SimulationState, parent_id::Int,
        chain_id::Int, next_id::Int, inf_time::Real;
        type_idx::Union{Int, NoTypeLabels} = NoTypeLabels(), prepare = _no_prepare,
        place = nothing
    )
    T = _timetype(state)
    s = IndividualState{T}()
    s[:infected] = false

    # Build `Individual{T}` directly (not the keyword constructor) so the type
    # matches `state.individuals`, whatever `T` is: seed cases pass a plain
    # `Float64` infection time but must still land as `Individual{T}` under AD.
    ind = Individual{T}(
        next_id, parent_id,
        state.current_generation + (parent_id == 0 ? 0 : 1),
        chain_id, convert(T, inf_time), one(T), one(T), Int[], s, nothing
    )

    parent_id == 0 || register_lineage!(state.rng, next_id, parent_id, place)
    _set_type!(ind, type_idx)
    prepare(ind)
    _apply_attributes!(state.attributes, state.rng, ind)

    return ind
end

_no_prepare(ind) = nothing
_set_type!(contact, ::NoTypeLabels) = nothing
_set_type!(contact, idx::Int) = (contact.state[:type] = idx)

"""
    make_contact!(state, parent, infection_time; type_idx = NoTypeLabels(), place)

Add one new contact of the case `parent`, exposed at `infection_time` (days),
to the outbreak, and return it. Its population characteristics are drawn
when it is created.

Only needed when writing a new transmission model. The simulation calls it
for every contact drawn from a branching process's offspring distribution, or
from [`generate_offspring`](@ref) in a model that defines it. A model that
creates new people inside its [`contacts_of`](@ref) calls it directly,
returning each contact with its infection time. A model whose contacts are
all new and share one generation time is simpler written as
`generate_offspring`; `contacts_of` earns its keep where the model times each
contact itself, as here, where every route out of a case has its own delay:

```julia
function EpiBranch.contacts_of(m::MyModel, parent, state::SimulationState)
    map(m.routes) do route
        t = parent.infection_time + rand(state.rng, route.delay)
        (make_contact!(state, parent, t), t)
    end
end
```

The simulation does everything else: it applies interventions to the case
and its contacts, decides whether each contact is infected, draws the natural
history of new cases and updates the case counts.
"""
function make_contact!(
        state::SimulationState, parent::Individual,
        infection_time::Real;
        type_idx::Union{Int, NoTypeLabels} = NoTypeLabels(),
        place = length(parent.secondary_case_ids) + 1
    )
    next_id = length(individuals(state)) + 1
    contact = _create_individual(
        state, parent.id, parent.chain_id,
        next_id, infection_time; type_idx, place
    )
    push!(parent.secondary_case_ids, next_id)
    push!(individuals(state), contact)
    return contact
end

# Take a contact back out of the outbreak: it was made as a person by
# `make_contact!`, but the meeting it stands for never happened (see
# `prevents_contact`). It is removed from the contacts of its infector, so
# neither `contacts` nor tracing reaches it, and it is marked so that `linelist`
# does not list it as a person who was exposed and escaped.
function _unmake_contact!(parent::Individual, contact::Individual)
    idx = findlast(==(contact.id), parent.secondary_case_ids)
    idx === nothing || deleteat!(parent.secondary_case_ids, idx)
    contact.state[:_withdrawn] = true
    return nothing
end

_is_withdrawn(ind::Individual) = get(ind.state, :_withdrawn, false)::Bool

"""
    resolve_transitions!(state, individual)

Draw a case's natural history: the time of each step in the model's
`progression` (becoming infectious, symptom onset, hospitalisation, outcome)
and which outcome it reaches first. The results are recorded on
`individual.state` (`:infectious_time`, `:onset_time`, `:outcome`,
`:outcome_time` and whatever else each step records).

The built-in simulation calls this for every new case. Only a new
transmission model that runs its own simulation loop needs to call it, once
per case, after the case's population characteristics and intervention
information are set. The steps come from the model's `progression`, placed on
the outbreak when it is built with [`new_state`](@ref EpiBranch.new_state).

If the infection was stopped before symptom onset (see
[`abort_infection!`](@ref EpiBranch.abort_infection!)), its natural history
ends at that time. Steps that take effect before then stand; any step that
would take effect at or after it is undone, and steps that follow from an
undone one do not happen. Undoing restores each entry a step set on
`individual.state`, so a transition must record its results by setting
entries there rather than by changing a vector or dictionary it finds there.
"""
resolve_transitions!(state::SimulationState, individual) =
    _resolve_transitions!(state, individual, state.transitions)

# `transitions` is `state.transitions`, or the `Tuple` the race took from it.
function _resolve_transitions!(state::SimulationState, individual, transitions)
    isempty(transitions) && return nothing
    # When a reinfection occurs, `close_episode!` archives the state of the
    # previous episode wholesale, outcome included, before this runs again
    # for the new episode. Left in place, that outcome would outlive the
    # episode it came from and backdate isolation, tracing and outcome-based
    # likelihoods for the new one.
    delete!(individual.state, :outcome)
    delete!(individual.state, :outcome_time)
    delete!(individual.state, :outcome_ends_course)
    _each(transitions) do transition
        initialise_individual!(transition, individual, state)
        return nothing
    end
    # Branch once per case: a check inside the loop measurably slows every
    # progression model, although almost no case is aborted.
    if _infection_aborted(individual)
        _resolve_before_abort!(
            transitions, individual, state, infection_aborted_time(individual)
        )
    else
        _each(transitions) do transition
            resolve_individual!(transition, individual, state)
            return nothing
        end
    end
    _finalise_terminal!(individual, transitions)
    return nothing
end

# Resolve the transitions of an aborted infection in order, undoing each one
# that takes effect at or after the abort. Transitions record when they happen
# under `_time` keys (`:hospitalised_time`, `:admission_time`,
# `:death_candidate_time`, ...), so reading those keys applies the same check to
# every transition, built-in or user-defined, whatever state it is timed from.
#
# `kept` holds the state as the transitions that stood left it: copied once per
# case, then brought up to date with only the keys each such transition
# changed.
function _resolve_before_abort!(transitions, individual, state, aborted_t)
    kept = copy(individual.state)
    for transition in transitions
        # `kept` still shares the `:_removal_entries` vector of
        # `individual.state`, left over from the last `copy` or restore
        # below. `_push_removal_entry!` grows that vector in place; without
        # this call, a push here would reach back into `kept`, and the
        # entry would survive an undo meant to remove it.
        _detach_removal_history!(individual.state)
        resolve_individual!(transition, individual, state)
        if _writes_time_from(individual.state, kept, aborted_t)
            # The uniform a group of siblings shares belongs to the group
            # rather than to whichever of them first needed it, so it joins the
            # state the undo restores: the next sibling then reads the same
            # value instead of drawing a fresh one, and the group still
            # partitions a case the abort cut short.
            for key in _shared_draw_keys(transition)
                haskey(individual.state, key) && (kept[key] = individual.state[key])
            end
            empty!(individual.state)
            merge!(individual.state, kept)
        else
            _catch_up!(kept, individual.state)
        end
    end
    return nothing
end

# Marks a key that was absent before a transition ran. A private instance
# compares unequal to anything a transition could store.
struct _Absent end
const _ABSENT = _Absent()

function _writes_time_from(after, before, t)
    for (key, value) in after
        # Identity first: it needs no dispatch on the stored value and rules
        # out almost every key.
        get(before, key, _ABSENT) === value && continue
        value isa Real && isfinite(value) && value >= t || continue
        isequal(get(before, key, nothing), value) && continue
        # Only a changed value at or after the abort gets this far, so building the
        # key's name here costs nothing on the other keys.
        endswith(String(key), "_time") || continue
        return true
    end
    return false
end

# Bring `kept` up to date with `current` after a transition that stood.
function _catch_up!(kept, current)
    for (key, value) in current
        get(kept, key, _ABSENT) === value || (kept[key] = value)
    end
    # Every key of `current` is now in `kept`, so a surplus means the
    # transition deleted keys.
    length(kept) > length(current) && filter!(kv -> haskey(current, first(kv)), kept)
    return nothing
end

_iter_risks(::Nothing) = ()
_iter_risks(r::Risk) = (r,)
_iter_risks(rs) = rs

# ── Susceptibility and infectiousness as default risk sources ────────
#
# The host's susceptibility and the infector's infectiousness are not
# special engine rules. They are default risk sources on the same
# [`competing_risk`](@ref) surface interventions use: the engine composes
# them with the user's interventions and privileges neither, and a user
# could replace or extend them the same way.

"""Partial susceptibility of the exposed person: a contact whose
`susceptibility` is below 1 escapes infection with probability
`1 - susceptibility`. Applied to every exposure in a branching process, like
an intervention's [`competing_risk`](@ref)."""
struct HostSusceptibility end
function competing_risk(::HostSusceptibility, parent, contact, state)
    return contact.susceptibility < 1.0 ?
        Risk(block_probability = 1.0 - contact.susceptibility) : nothing
end

"""Reduced infectiousness of the infector: a case whose `infectiousness` is
below 1 fails to infect each contact with probability `1 - infectiousness`.
Applied to every exposure in a branching process, like an intervention's
[`competing_risk`](@ref)."""
struct InfectorInfectiousness end
function competing_risk(::InfectorInfectiousness, parent, contact, state)
    return parent.infectiousness < 1.0 ?
        Risk(block_probability = 1.0 - parent.infectiousness) : nothing
end

"""Only infected people transmit. A contact who was not infected can still
be followed up for its own contacts (for example to trace contacts of
contacts, see [`keep_active`](@ref)), but none of those contacts is infected
through them. Has no effect when everyone being followed is infected."""
struct InfectiousSource end
function competing_risk(::InfectiousSource, parent, contact, state)
    return is_infected(parent) ? nothing : Risk(block_probability = 1.0)
end

"""Immunity after infection: a person who has been infected cannot be
infected again until [`susceptible_again_time`](@ref), which is `Inf` (never)
unless a natural-history step sets it. Every model over a fixed population,
built in or written against [`contacts_of`](@ref), applies it to every settled
member once its `progression` can reach `:susceptible_again`, with no change
needed to how it names contacts. A model allows reinfection by adding a step
to its `progression` that sets `:susceptible_again_time` and declares
`:susceptible_again` through [`produced_states`](@ref). A step that sets the
time without declaring the state is ignored. When the person is reinfected, the
earlier infection is kept as a past episode (see [`close_episode!`](@ref))."""
struct HostImmunity end
function competing_risk(::HostImmunity, parent, contact, state)
    is_infected(contact) || return nothing
    return Risk(block_probability = 1.0, release_time = susceptible_again_time(contact))
end

"""End of a transmission route's window: no infection happens at or after
the earliest of the route's `until` events for the infector (death, recovery,
burial and so on), because the infector stopped transmitting by that route
before the contact would have happened. Routes without `until` (the default)
are not affected."""
struct WindowCensor end
function competing_risk(::WindowCensor, parent, contact, state)
    until = get(contact.state, :censor_until, nothing)
    until === nothing && return nothing
    t_end = _close_at(parent, (Symbol(s, :_time) for s in until))
    isfinite(t_end) || return nothing
    return Risk(event_time = t_end, block_probability = 1.0)
end

"""Stopped infections: a case whose infection was stopped before symptom
onset ([`abort_infection!`](@ref EpiBranch.abort_infection!), as post-exposure
vaccination with [`RingVaccination`](@ref) does) infects nobody from that
time on, whether or not the intervention that stopped it is still active."""
struct AbortedInfection end
function competing_risk(::AbortedInfection, parent, contact, state)
    _infection_aborted(parent) || return nothing
    return Risk(event_time = infection_aborted_time(parent), block_probability = 1.0)
end

# The built-in risk sources, in the order they apply. The calls are written out
# because a loop over a tuple of more than four distinct types is not
# union-split and would dispatch dynamically on every edge, for every model.
function _builtin_risk_blocks(parent, contact, state, transmission_time)
    _risk_blocks(InfectiousSource(), parent, contact, state, transmission_time) &&
        return true
    _risk_blocks(HostImmunity(), parent, contact, state, transmission_time) &&
        return true
    _risk_blocks(WindowCensor(), parent, contact, state, transmission_time) &&
        return true
    _risk_blocks(AbortedInfection(), parent, contact, state, transmission_time) &&
        return true
    _risk_blocks(HostSusceptibility(), parent, contact, state, transmission_time) &&
        return true
    _risk_blocks(InfectorInfectiousness(), parent, contact, state, transmission_time) &&
        return true
    return false
end

# The built-in sources the models over a fixed population compose, where each
# pair draws its contact times from a kernel. Only two of the six apply there.
# Two can never apply: an infector has settled and so is infected by
# construction, and route censoring is the infectious window's job rather than
# a tag written on a contact. The other two, the per-individual
# susceptibility and infectiousness, are rate multipliers on those models
# rather than per-contact blocks: each one scales the hazard a pair meets at
# (`_traits_scaled_draw`) or the pressure a susceptible absorbs, so resolving
# them here again would count them twice. `HostImmunity` does apply: a
# candidate the race proposes can be a settled member offered again once the
# race allows reinfection (see `_allows_reinfection` in sellke.jl), and this
# is where that candidate is held back until `susceptible_again_time`.
function _sellke_builtin_risk_blocks(parent, contact, state, transmission_time)
    _risk_blocks(HostImmunity(), parent, contact, state, transmission_time) &&
        return true
    return _risk_blocks(AbortedInfection(), parent, contact, state, transmission_time)
end

"""Apply one risk source's [`competing_risk`](@ref)(s) to a transmission;
return `true` if any active risk blocks it. Built-in risk sources and
interventions share this single risk-evaluation path."""
function _risk_blocks(source, parent, contact, state, transmission_time)
    risks = _iter_risks(competing_risk(source, parent, contact, state))
    return _risks_block(risks, parent, contact, state, transmission_time)
end

# Where a risk's time or probability is drawn from. A number draws nothing,
# and asks for no stream of its own.
_risk_stream(::Real, rng, pair, purpose) = rng
_risk_stream(value, rng, pair, purpose) = stream(rng, pair, purpose)

# A call per kind of answer `competing_risk` gives, so a source that answers
# with one of a few types has each loop compiled for its own type. A stream's
# purpose does not name the source: two scenarios that differ in the type of a
# source, or in a wrapper around it, then draw the same values for a pair.
function _risks_block(risks, parent, contact, state, transmission_time)
    rng = state.rng
    pair = (parent.id, contact.id)
    for (i, risk) in enumerate(risks)
        event_rng = _risk_stream(risk.event_time, rng, pair, (:risk_event, i))
        event_t = _sample_time(risk.event_time, event_rng, parent, contact, state)
        _constant_threshold(rng, event_t, 0.0, parent)
        event_t > transmission_time && continue
        release_rng = _risk_stream(risk.release_time, rng, pair, (:risk_release, i))
        release_t = _sample_time(risk.release_time, release_rng, parent, contact, state)
        _constant_threshold(rng, release_t, Inf, parent)
        transmission_time < release_t || continue
        prob_rng = _risk_stream(risk.block_probability, rng, pair, (:risk_probability, i))
        prob = sample_value(risk.block_probability, prob_rng, parent, contact, state)
        prob <= 0.0 && continue
        prob >= 1.0 && return true
        # Drawn from `Bernoulli(prob)` rather than compared against a raw
        # uniform, so `prob` can be a number type a differentiation backend
        # recognises as a distribution parameter (see docs/src/tutorials/
        # inference.md, "Gradients of simulated outcomes") instead of only a
        # `Float64` threshold.
        _draw_decision(stream(rng, pair, (:block, i)), prob) &&
            return true
    end
    return false
end

"""
    transmission_risks(model) -> iterable of risk sources

Ways in which the transmission model itself can stop a contact becoming
infected, applied alongside susceptibility, infectiousness and the
interventions. Only needed when writing a new model. For example, a
metapopulation model in which transmission between two places succeeds only
with some probability returns a source here, so that probability acts on
every contact while the contact is still made (and can still be traced).
Each source defines [`competing_risk`](@ref). Returns none by default.
"""
transmission_risks(::TransmissionModel) = ()

# The outcome of the composed risks for one proposed transmission: it went
# through, it was blocked but the contact still happened, or a source that
# stops the meeting itself blocked it and there was no contact either (see
# `prevents_contact`).
const _NOT_BLOCKED = 0
const _BLOCKED = 1
const _CONTACT_PREVENTED = 2

"""What the risks decide about the `parent` → `contact` transmission at
`transmission_time`: `_NOT_BLOCKED`, `_BLOCKED` where a risk blocked it but the
contact still happened, or `_CONTACT_PREVENTED` where a source that
[`prevents_contact`](@ref EpiBranch.prevents_contact) blocked it. The sources
are the built-in ones (host susceptibility, infector infectiousness, …)
first, then any the model contributes through [`transmission_risks`](@ref),
then the interventions in stack order. The first to block wins the
transmission, but a block by a source that leaves the contact standing does not
hide a later source that prevents the contact. Only such later sources are still
asked.

Every model resolves a transmission through this one function, on each
candidate infection time the race proposes, so an intervention writes one
[`Risk`](@ref) for all of them. The risk's effect on the epidemic still
differs: a single exposure (a branching-process contact, or one a model names
through [`contacts_of`](@ref)) is lost when it is blocked, while a pair that
draws its contacts from a kernel comes round again, as the race redraws its
contact interval, so blocking a fraction of the contacts thins the hazard by
the same fraction. `builtin_blocks` is where the two part company, dropping
four of the built-in sources for a kernel pair: two that cannot apply there,
and the per-individual susceptibility and infectiousness, which the
contact-interval draw already folds in.
Nothing is drawn from the rng unless a risk actually applies."""
function _composed_risks_block(
        state::SimulationState, parent, contact,
        transmission_time, model_risks, interventions,
        builtin_blocks = _builtin_risk_blocks
    )
    level = builtin_blocks(parent, contact, state, transmission_time) ?
        _BLOCKED : _NOT_BLOCKED
    level = _walk_risks(level, model_risks, parent, contact, state, transmission_time)
    return _walk_risks(level, interventions, parent, contact, state, transmission_time)
end

# The sources in order, passing on how far the transmission has been blocked. A
# tuple is walked element by element so each call is resolved when the method
# is compiled; a call through a vector of mixed types is resolved at run time
# instead, which boxes `transmission_time` on every call.
_walk_risks(level, ::Tuple{}, parent, contact, state, transmission_time) = level
@inline function _walk_risks(level, sources::Tuple, parent, contact, state, transmission_time)
    level = _step_risks(level, first(sources), parent, contact, state, transmission_time)
    level == _CONTACT_PREVENTED && return level
    return _walk_risks(level, Base.tail(sources), parent, contact, state, transmission_time)
end
function _walk_risks(level, sources, parent, contact, state, transmission_time)
    for source in sources
        level = _step_risks(level, source, parent, contact, state, transmission_time)
        level == _CONTACT_PREVENTED && return level
    end
    return level
end

# One source's turn. Once the transmission is blocked, only a source that
# prevents the contact is still asked, so a stack without one draws no more than
# before.
@inline function _step_risks(level, source, parent, contact, state, transmission_time)
    if level == _NOT_BLOCKED
        _risk_blocks(source, parent, contact, state, transmission_time) || return level
        return prevents_contact(source) ? _CONTACT_PREVENTED : _BLOCKED
    end
    prevents_contact(source) &&
        _risk_blocks(source, parent, contact, state, transmission_time) &&
        return _CONTACT_PREVENTED
    return level
end

"""Apply attributes function to an individual. No-op for NoAttributes."""
_apply_attributes!(::NoAttributes, rng, ind) = nothing
_apply_attributes!(f, rng, ind) = f(rng, ind)
function _apply_attributes!(builders::Union{Tuple, AbstractVector}, rng, ind)
    for build! in builders
        _apply_attributes!(build!, rng, ind)
    end
    return nothing
end

"""
A population characteristic drawn once per group and shared by every member
of that group, such as a household's reporting probability. The group is
whatever the individual has under `group_key`, set by [`groups`](@ref) or an
earlier entry in `attributes`. Each group's value is drawn when its first
member is created and kept for the rest of the outbreak.

Create one with [`group_attribute`](@ref).
"""
struct GroupAttribute{D}
    key::Symbol
    group_key::Symbol
    propensity::D
    cache::Dict{Any, Any}
end

function _apply_attributes!(attribute::GroupAttribute, rng, ind)
    haskey(ind.state, attribute.group_key) || throw(
        ArgumentError(
            "group_attribute(:$(attribute.key)) needs :$(attribute.group_key) set on an individual " *
                "before it runs; list `groups(n; key = :$(attribute.group_key))`, or " *
                "another attributes function setting that key, ahead of it."
        )
    )
    group = ind.state[attribute.group_key]
    ind.state[attribute.key] = get!(attribute.cache, group) do
        rand(stream(rng, group, attribute.key), resolve(attribute.propensity, ind))
    end
    return nothing
end

"""Attributes for one run. An element that caches per-run draws (a
[`GroupAttribute`](@ref EpiBranch.GroupAttribute)) gets a fresh, empty cache,
so one attributes object can be reused across runs and across threads, each
run drawing its own values. Everything else passes through."""
_fresh_attributes(x) = x
function _fresh_attributes(a::GroupAttribute)
    return GroupAttribute(a.key, a.group_key, a.propensity, Dict{Any, Any}())
end
_fresh_attributes(xs::Union{Tuple, AbstractVector}) = map(_fresh_attributes, xs)

# ── Attributes function constructors ─────────────────────────────────

"""
    clinical_presentation(; incubation_period, prob_asymptomatic = 0.0)

Give each case an incubation period and a symptom onset time, and decide whether it is asymptomatic.
Pass the result as `attributes` to [`ModelSpec`](@ref).

- `incubation_period`: distribution of the time from infection to symptom
  onset, in days. Every case gets a draw from it, asymptomatic or not
  (`:incubation_period`), and a symptomatic case's onset time is its infection
  time plus that draw. Give a distribution or a function of the random number
  generator and the individual, `(rng, ind) -> value`, to let the draw depend
  on a trait. `:asymptomatic` is set before the draw, which lets the function
  give asymptomatic cases their own timing. Closed forms that read the
  incubation period directly accept a distribution but not a function.
- `prob_asymptomatic`: probability that a case never develops symptoms
  (default 0). Asymptomatic cases have no onset time (`NaN`), but keep their incubation
  period, the time onset would have happened, which
  [`incubation_linked_generation_time`](@ref) and an
  [`Infectiousness`](@ref) window with `from = :onset` use. Give a number,
  a distribution (one probability drawn per case) or a function of the random
  number generator and the individual, `(rng, ind) -> probability`, for
  example to make it depend on age.

[`Isolation`](@ref) needs these onset times, and [`linelist`](@ref) reports
them as `date_onset`.

An asymptomatic case transmits exactly as a symptomatic one does, because this
function takes no relative infectiousness. To make asymptomatic
cases less (or more) infectious, list [`transmission_traits`](@ref) after it
with an `infectiousness` that reads `ind.state[:asymptomatic]`.
Use `transmission_traits` for traits known when the case is created (age, sex,
whether the case is asymptomatic), because it draws its factor then. A change
during the infection, such as tracing or quarantine, needs an intervention.
The tutorial "Making cases more or less infectious" compares the options.
Other links between symptoms and
infectiousness (more contacts, a shorter infectious period, a within-host
trajectory that drives onset) are written by the user; the asymptomatic-cases
tutorial shows each. A builder that replaces this one sets `:asymptomatic` and
`:incubation_period` (the time onset happens, or would have happened for an
asymptomatic case), from which the onset time follows.

# Examples

Symptomatic-only with a log-normal incubation period:

```julia
attributes = clinical_presentation(incubation_period = LogNormal(1.6, 0.5))
```

With 30% asymptomatic:

```julia
attributes = clinical_presentation(
    incubation_period = LogNormal(1.6, 0.5),
    prob_asymptomatic = 0.3,
)
```

Per-individual asymptomatic probability drawn from a Beta:

```julia
attributes = clinical_presentation(
    incubation_period = LogNormal(1.6, 0.5),
    prob_asymptomatic = Beta(2, 8),
)
```

Age-conditional (children much more likely to be asymptomatic; list
after `demographics` so `:age` is set first):

```julia
attributes = [
    demographics(age_distribution = Uniform(0, 90)),
    clinical_presentation(
        incubation_period = LogNormal(1.6, 0.5),
        prob_asymptomatic = (rng, ind) -> ind.state[:age] < 18 ? 0.6 : 0.2,
    ),
]
```

Asymptomatic cases that are half as infectious as symptomatic ones (list
`transmission_traits` after `clinical_presentation` so `:asymptomatic` is set
first):

```julia
attributes = [
    clinical_presentation(
        incubation_period = LogNormal(1.6, 0.5),
        prob_asymptomatic = 0.3,
    ),
    transmission_traits(
        infectiousness = (rng, ind) -> ind.state[:asymptomatic] ? 0.5 : 1.0,
    ),
]
```

Asymptomatic cases with their own incubation period, here a shorter one
(`:asymptomatic` is already set when the function runs):

```julia
attributes = clinical_presentation(
    incubation_period = (rng, ind) -> rand(
        rng, ind.state[:asymptomatic] ? LogNormal(1.2, 0.5) : LogNormal(1.6, 0.5)
    ),
    prob_asymptomatic = 0.3,
)
```

See also [`demographics`](@ref), [`transmission_traits`](@ref).
"""
function clinical_presentation(;
        incubation_period,
        prob_asymptomatic = 0.0
    )
    return ClinicalPresentation(incubation_period, prob_asymptomatic)
end

struct ClinicalPresentation{D, P}
    incubation_period::D
    prob_asymptomatic::P
end

function onset_law(c::ClinicalPresentation)
    return (incubation_period = c.incubation_period, prob_asymptomatic = c.prob_asymptomatic)
end

function (clinical::ClinicalPresentation)(rng, ind)
    rng = stream(rng, ind.id, :clinical_presentation)
    pa = sample_value(clinical.prob_asymptomatic, rng, ind)
    # A case already marked symptomatic (it has a listed onset) stays
    # symptomatic for the builders that read the flag later.
    is_asymp = _draw_below(rng, pa) & !(get(ind.state, :asymptomatic, true) === false)
    ind.state[:asymptomatic] = is_asymp
    ind.state[:incubation_period] = _sample_time(clinical.incubation_period, rng, ind)
    return _set_onset_from_incubation!(ind)
end

"""
    _set_onset_from_incubation!(ind)

Set `:onset_time` to `infection_time + :incubation_period` from the
stored host incubation period. Asymptomatic individuals get a `NaN`
onset, and so does an infection aborted before onset, which never reaches
it; their incubation period stays recorded, as the time onset would have
happened. Applies when `:incubation_period` is present on the individual.
"""
function _set_onset_from_incubation!(ind::Individual)
    haskey(ind.state, :incubation_period) || return nothing
    inc = _state_real(ind.state, :incubation_period, NaN)
    ind.state[:onset_time] = isnan(inc) || get(ind.state, :asymptomatic, false)::Bool ||
        _infection_aborted(ind) || _symptoms_prevented(ind) ? NaN :
        ind.infection_time + inc
    return nothing
end

"""
    demographics(; age_distribution=NoAgeDistribution(), age_range=(0, 90), prob_female=0.5)

Give each person an age (`:age`, whole years) and a sex (`:sex`, `:female`
or `:male`). Pass the result as `attributes` to [`ModelSpec`](@ref); list it
before any population characteristic that reads the age.

- `age_distribution`: distribution of ages. Draws are rounded down and kept
  within `age_range`. If it is left out, ages are drawn uniformly from
  `age_range`.
- `age_range`: youngest and oldest age as a tuple (default `(0, 90)`).
- `prob_female`: probability that a person is female (default 0.5). A number, a
  `Distribution` or an `(rng, ind)` function, drawn once per person.

# Examples
```julia
attributes = demographics(age_distribution = Gamma(4.0, 9.0), prob_female = 0.52)

# age-dependent asymptomatic fraction
attributes = [
    demographics(age_range = (0, 85)),
    clinical_presentation(
        incubation_period = LogNormal(1.6, 0.5),
        prob_asymptomatic = (rng, ind) -> ind.state[:age] < 18 ? 0.6 : 0.2,
    ),
]
```
"""
function demographics(;
        age_distribution::Union{Distribution, NoAgeDistribution} = NoAgeDistribution(),
        age_range::Tuple{Int, Int} = (0, 90),
        prob_female = 0.5
    )
    return Demographics(
        age_distribution, age_range, prob_female isa Real ? float(prob_female) : prob_female
    )
end

"""
    age_bands(edges, proportions)
    age_bands(df; lower = :lower, upper = :upper, proportion = :proportion)

Build an age distribution from age bands and the share of the population in
each, the form census tables come in. The result is a `MixtureModel` of
`Uniform` distributions, one per band, weighted by `proportions`. Pass it as
the `age_distribution` of [`demographics`](@ref).

`edges` are the band boundaries in years, increasing, with one more entry than
`proportions`: `[0, 5, 18, 65, 90]` gives the four bands 0 to 5, 5 to 18, 18
to 65 and 65 to 90. Every band needs a finite upper edge: give an open-ended
band such as "65+" the oldest age to use. `demographics` rounds ages down, which
gives ages 0 to 4 for the band from 0 to 5. `proportions` need not sum to one;
they are rescaled.

The table method takes the band edges from the columns `lower` and `upper`,
and the shares from `proportion`. Bands must be listed in order and be
contiguous, each starting where the one before ends.

# Examples
```julia
ages = age_bands([0, 5, 18, 65, 90], [0.06, 0.16, 0.60, 0.18])
attributes = demographics(age_distribution = ages, age_range = (0, 89))

df = DataFrame(lower = [0, 5, 18], upper = [5, 18, 90], proportion = [0.1, 0.2, 0.7])
ages = age_bands(df)
```
"""
function age_bands(edges::AbstractVector{<:Real}, proportions::AbstractVector{<:Real})
    n = length(proportions)
    n >= 1 || throw(ArgumentError("proportions needs at least one band"))
    length(edges) == n + 1 || throw(
        ArgumentError(
            "edges has $(length(edges)) entries for $n proportions; " *
                "expected $(n + 1), one more than the number of bands"
        )
    )
    all(isfinite, edges) || throw(ArgumentError("edges must all be finite"))
    all(diff(edges) .> 0) || throw(ArgumentError("edges must be strictly increasing"))
    all(isfinite, proportions) && all(>=(0), proportions) || throw(
        ArgumentError("proportions must be finite and non-negative")
    )
    total = sum(proportions)
    total > 0 || throw(ArgumentError("proportions must not all be zero"))
    bands = [Uniform(float(edges[i]), float(edges[i + 1])) for i in 1:n]
    return MixtureModel(bands, Categorical(float.(proportions) ./ total))
end

function age_bands(
        df::AbstractDataFrame; lower::Symbol = :lower, upper::Symbol = :upper,
        proportion::Symbol = :proportion
    )
    for c in (lower, upper, proportion)
        hasproperty(df, c) || throw(ArgumentError("the table has no column :$c"))
    end
    nrow(df) >= 1 || throw(ArgumentError("the table has no rows"))
    lo = df[!, lower]
    hi = df[!, upper]
    (any(ismissing, lo) || any(ismissing, hi) || any(ismissing, df[!, proportion])) &&
        throw(ArgumentError("the table has missing values"))
    all(lo[2:end] .== hi[1:(end - 1)]) || throw(
        ArgumentError("bands must be contiguous: each `$lower` must equal the previous `$upper`")
    )
    return age_bands(vcat(lo[1], hi), collect(df[!, proportion]))
end

"""Callable population characteristic `demographics` returns. Has a type,
rather than being a bare closure, so [`EpiBranch.offspring_law_unchanged`](@ref)
can recognise it as leaving the offspring law unchanged."""
struct Demographics{D, F}
    age_distribution::D
    age_range::Tuple{Int, Int}
    prob_female::F
end

function (d::Demographics)(rng, ind)
    rng = stream(rng, ind.id, :demographics)
    ind.state[:age] = _sample_age(rng, d.age_distribution, d.age_range)
    return ind.state[:sex] = rand(rng) < sample_value(d.prob_female, rng, ind) ? :female : :male
end

_sample_age(rng, ::NoAgeDistribution, age_range) = rand(rng, age_range[1]:age_range[2])
function _sample_age(rng, dist::Distribution, age_range)
    return clamp(floor(Int, rand(rng, dist)), age_range...)
end

"""
    groups(n_groups::Integer; key::Symbol = :group)

Assign each person at random to one of `n_groups` equally likely groups,
numbered `1` to `n_groups` and recorded under `key` (default `:group`). A
group can stand for a community, a health area or a household; it is what
[`GroupVaccination`](@ref) and [`group_attribute`](@ref) work on.

Groups are assigned independently of who infected whom, so transmission does
not cluster within them. To make it cluster, use a multi-type
[`BranchingProcess`](@ref) with one type per group and a next-generation
matrix with most transmission within types, and use the type itself as the
group in `GroupVaccination(...; group_key = :type)`. [`group_attribute`](@ref)
and [`vaccine_acceptance`](@ref) can group by `:type` too, because a person's
type is set before their population characteristics are drawn.

# Examples

Twenty equally likely communities:

```julia
attributes = groups(20)
```

A named unit, for a builder that also sets other fields:

```julia
attributes = [groups(10; key = :household), clinical_presentation(...)]
```

See also [`GroupVaccination`](@ref), [`vaccine_acceptance`](@ref).
"""
function groups(n_groups::Integer; key::Symbol = :group)
    n_groups >= 1 || throw(ArgumentError("n_groups must be at least 1, got $n_groups"))
    return Groups(n_groups, key)
end

"""Callable population characteristic `groups` returns. Has a type, rather
than being a bare closure, so [`EpiBranch.offspring_law_unchanged`](@ref) can
recognise it as leaving the offspring law unchanged."""
struct Groups
    n_groups::Int
    key::Symbol
end

function (g::Groups)(rng, ind)
    return ind.state[g.key] = rand(stream(rng, ind.id, :groups), 1:g.n_groups)
end

"""
    transmission_traits(; susceptibility = 1.0, infectiousness = 1.0)

Give each person a susceptibility and an infectiousness. Pass the result as
`attributes` to [`ModelSpec`](@ref).

- `susceptibility`: probability that an exposed person is infected.
- `infectiousness`: probability that each contact the person makes once
  infected leads to infection, so 0.5 halves the number they infect.

The factor is drawn once, when the case is created, and cannot depend on
anything that happens later. To reduce transmission from the time of an event
such as tracing or isolation, use an intervention (its
[`transmission_risks`](@ref EpiBranch.transmission_risks) and
[`competing_risk`](@ref EpiBranch.competing_risk)); to limit transmission to
certain disease states, use the `from` and `until` of an
[`Infectiousness`](@ref) window. The tutorial "Making cases more or less
infectious" compares the options.

Both default to 1 (no change). In the continuous-time models
([`HomogeneousProcess`](@ref), [`MixingProcess`](@ref), network and household
models) both instead
multiply the rate of transmission, which lowers the chance of infection only
over an infectious period of limited length.

Each argument can be a number given to everyone, a distribution drawn once
per person, or a function of the random number generator and the individual,
`(rng, ind) -> value`, for example to make it depend on age (list
[`demographics`](@ref) first so the age is set).

# Examples

Constant per-contact infection probability:

```julia
attributes = transmission_traits(susceptibility = 0.3)
```

Per-individual heterogeneity:

```julia
attributes = transmission_traits(
    susceptibility = Beta(2, 5),
    infectiousness = Beta(8, 2),
)
```

Age-conditional susceptibility (list after `demographics` so `:age` is
set first):

```julia
attributes = [
    demographics(age_distribution = Uniform(0, 90)),
    transmission_traits(
        susceptibility = (rng, ind) -> ind.state[:age] >= 65 ? 0.8 : 0.3,
    ),
]
```

For rules this function does not cover, an `attributes` entry can set the
fields directly, as in `(rng, ind) -> (ind.susceptibility = ...)`. Such a
closure sends `loglikelihood(::ChainSizes, model)` and `chain_size_distribution`
to simulation rather than their analytical path, since
[`EpiBranch.offspring_law_unchanged`](@ref) cannot tell what a bare function does; wrap it in its own callable type with a
method on that trait to get the analytical path back.

See also [`clinical_presentation`](@ref), [`demographics`](@ref).
"""
function transmission_traits(;
        susceptibility = 1.0,
        infectiousness = 1.0
    )
    return TransmissionTraits(
        susceptibility, infectiousness,
        _trait_sampler(susceptibility), _trait_sampler(infectiousness)
    )
end

"""Callable population characteristic `transmission_traits` returns. Keeps
the original `susceptibility`/`infectiousness` arguments alongside the
samplers built from them, so [`EpiBranch.offspring_law_unchanged`](@ref) can
tell a neutral value (the default `1.0`) from one that thins transmission."""
struct TransmissionTraits{S, I, SF, IF}
    susceptibility::S
    infectiousness::I
    sus_sampler::SF
    inf_sampler::IF
end

function (traits::TransmissionTraits)(rng, ind)
    ind.susceptibility = traits.sus_sampler(stream(rng, ind.id, :susceptibility), ind)
    return ind.infectiousness = traits.inf_sampler(stream(rng, ind.id, :infectiousness), ind)
end

# Neutral only for a bare `1`; a distribution or function might also always
# give 1, but that can't be told without drawing from it, so it counts as a
# change, conservatively.
_trait_is_neutral(x::Real) = isone(x)
_trait_is_neutral(x) = false
function offspring_law_unchanged(t::TransmissionTraits)
    return _trait_is_neutral(t.susceptibility) && _trait_is_neutral(t.infectiousness)
end

_trait_sampler(x) = (rng, ind) -> sample_value(x, rng, ind)

"""
    group_attribute(key::Symbol; value, group_key = :group)

Give every member of a group the same value of a population
characteristic `key`, drawn once per group, such as a household's reporting
probability or a community's acceptance of vaccination. The value lasts for
the whole outbreak.

`value` can be a number, a distribution or a function of the random number
generator and the individual, `(rng, ind) -> value`; a function is called for
the first member created in each group. The value can have any type, such as
a `Symbol` for a category. List [`groups`](@ref), or another
entry that sets `group_key`, earlier in `attributes`; a person without it
raises an error. Each simulation draws its own group values, so the same
`group_attribute` can be reused across simulations.

For example, share a reporting probability within each household:

```julia
attributes = [groups(50; key = :household),
    group_attribute(:reporting_probability; value = Beta(6, 4),
        group_key = :household)]
progression = [Reporting(
    delay = Exponential(2.0),
    probability = (rng, ind) -> ind.state[:reporting_probability])]
```

[`vaccine_acceptance`](@ref) is a convenience constructor for this operation.
"""
function group_attribute(key::Symbol; value, group_key::Symbol = :group)
    return GroupAttribute(key, group_key, value, Dict{Any, Any}())
end

"""
    vaccine_acceptance(; propensity, group_key = :group, key = :vaccine_acceptance)

Give each group a probability of accepting vaccination, shared by all its
members, recorded under `key` (default `:vaccine_acceptance`). Acceptance
tends to cluster by household or community, and the contacts who avoid
tracing are often the ones who decline a dose. The group is whatever the
person has under `group_key` (default `:group`, as set by [`groups`](@ref)),
so refusal clusters in the same unit [`GroupVaccination`](@ref) vaccinates.
List the entry that sets `group_key` before this one; a person without it
raises an error.

Use the value as a vaccination's `coverage` with a function such as
`coverage = (rng, ind) -> ind.state[:vaccine_acceptance]`.

`propensity` is a number, a distribution or a function
`(rng, ind) -> probability`, drawn once per group when its first member is
created. Each member then accepts or declines at random with that
probability. With a single number every group has the same probability, which
is the same as no grouping. With a distribution, the average coverage is the
same but coverage varies more between groups, some mostly vaccinated and
others mostly not. For a whole group to accept or decline together, use a
propensity of exactly 0 or 1, such as
`(rng, ind) -> Float64(rand(rng, Bernoulli(p)))`.

# Examples

Each community's coverage is Beta-distributed around a mean of 60%:

```julia
attributes = [groups(20),
    vaccine_acceptance(propensity = Beta(6, 4))]
gv = GroupVaccination(leaky_efficacy = 0.8,
    coverage = (rng, ind) -> ind.state[:vaccine_acceptance])
```

Households, under a key of their own:

```julia
attributes = [groups(50; key = :household),
    vaccine_acceptance(propensity = Beta(2, 2), group_key = :household)]
```

See also [`groups`](@ref), [`clinical_presentation`](@ref),
[`demographics`](@ref).
"""
function vaccine_acceptance(;
        propensity,
        group_key::Symbol = :group,
        key::Symbol = :vaccine_acceptance
    )
    return group_attribute(key; value = propensity, group_key)
end

# ── Intervention field validation ────────────────────────────────────

"""The information an intervention needs recorded on each person, such as
`:onset_time` for isolation, checked when the outbreak starts. Default: none."""
required_fields(::AbstractIntervention) = Symbol[]

"""Check that a person has all the information the interventions or
natural-history steps need (their [`required_fields`](@ref EpiBranch.required_fields)),
and raise an error naming the missing one and how to provide it."""
function _first_lacking_field(individual, items)
    for item in items, field in required_fields(item)
        haskey(individual.state, field) || return (item, field)
    end
    return nothing
end

function _throw_lacking_field(item, field)
    hint = _field_hint(field)
    return error("$(typeof(item)) requires field :$field on individuals. $hint")
end

function _validate_required_fields(individual, items)
    lacking = _first_lacking_field(individual, items)
    lacking === nothing || _throw_lacking_field(lacking...)
    return
end

function _field_hint(field::Symbol)
    hints = Dict(
        :onset_time => "Provide attributes = clinical_presentation(incubation_period = ...).",
        :asymptomatic => "Provide attributes = clinical_presentation(incubation_period = ...).",
        :incubation_period => "Provide attributes = clinical_presentation(incubation_period = ...).",
        :age => "Provide attributes = demographics(age_distribution = ...).",
        :sex => "Provide attributes = demographics(...)."
    )
    return get(
        hints, field,
        "Set this field via an attributes function, or add the step that " *
            "produces it to `progression`."
    )
end
