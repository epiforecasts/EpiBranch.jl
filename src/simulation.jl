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
    any(_reads_contacts, ivs) && any(rt -> rt[2] isa MassAction, continuation.rts) &&
        throw(
        ArgumentError(
            "cannot continue a mass-action run that kept no contacts with an intervention " *
                "that reads them, such as contact tracing or ring vaccination. Start the run " *
                "with the intervention wrapped in `Scheduled(intervention; start_time)` instead"
        )
    )
    changed = continuation_transmission(process, state, continuation)
    extinct = _sellke_race!(
        state, continuation.members, rng;
        routes = changed === nothing ? continuation.rts : changed.routes,
        interventions = isempty(ivs) ? () : _without_mass_campaigns(state, ivs),
        contacts = continuation.contacts, risks,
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
