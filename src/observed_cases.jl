# ── Starting an outbreak from observed cases ─────────────────────────
# A line list is a set of cases already infected, some with a known infector.
# The state built from it is the race of a branching process, run from those
# cases up to `now` and cut there. `simulate(model, state; max_time)` then
# continues it as it continues any cut run.
#
# Each observed case enters the race at its observed infection time. The rows
# naming a case as their infector are kept as its offspring. The model draws
# the rest, conditioned on those rows being all the contacts that fell by
# `now`.

const _MAX_CONDITIONING_ATTEMPTS = 100_000

# The offspring of a window, in which the contacts of an observed case are
# drawn given what is known of them. A case the table did not list draws from
# the offspring of the window as usual.
#
# For an observed case, the offspring count and each contact's time are drawn
# from the window together and kept only when exactly as many contacts of each
# type fall up to `now` as the table has rows of that type, made on this window,
# naming the case as their infector. The
# contacts the table already holds stand as they are; those that fall later
# are returned with their times. A case isolated at a known time infects no
# one after it, so contacts after that time are neither counted nor returned.
struct _ObservedOffspring{O, K, F, C, T <: Real}
    base::O
    kernel::K
    from::F
    from_key::Union{Symbol, Nothing}
    calendar::C
    known::Vector{Vector{Int}}   # per case, the observed contacts of each type
    cutoff::Vector{T}
    now::T
end

function (w::_ObservedOffspring)(rng, ind, state)
    ind.id <= length(w.known) || return draw_offspring(rng, w.base, ind, state)
    from_t = _state_time(ind, w.from, w.from_key)
    isfinite(from_t) || return 0
    known = w.known[ind.id]
    cut = min(w.now, w.cutoff[ind.id])
    kernel = _calendar_scaled_kernel(get_generation_time(w.kernel, ind), w.calendar, from_t)
    for _ in 1:_MAX_CONDITIONING_ATTEMPTS
        n = draw_offspring(rng, w.base, ind, state)
        counts = n isa Integer ? [Int(n)] : n
        counts isa Vector{Int} && length(counts) == length(known) || throw(
            ArgumentError(
                "starting from observed cases needs an offspring law that draws a " *
                    "number of contacts per case (or per type), not $(typeof(n))"
            )
        )
        later = [typeof(from_t)[] for _ in counts]
        seen = zeros(Int, length(counts))
        for (type, count) in enumerate(counts), _ in 1:count
            t = _window_infection_time(kernel, from_t, rng)
            t < ind.infection_time && continue
            if t <= cut
                seen[type] += 1
            elseif t > w.now && t <= w.cutoff[ind.id]
                push!(later[type], t - from_t)
            end
        end
        seen == known &&
            return length(later) == 1 ? OffspringTimes(only(later)) : _TypedOffsets(later)
    end
    throw(
        ArgumentError(
            "case $(ind.id) has $(sum(known)) known offspring by time $(w.now), which is " *
                "implausible under the model: its offspring law and generation time " *
                "gave no draw with that many in $_MAX_CONDITIONING_ATTEMPTS attempts. " *
                "Check the `parent_id` column, or use an offspring law or generation " *
                "time that allows it"
        )
    )
end

# Offspring of handed-over cases: keeps only the contacts after `now`.
struct _HandedOffOffspring{O, K, F, C, T <: Real}
    base::O
    kernel::K
    from::F
    from_key::Union{Symbol, Nothing}
    calendar::C
    cases::Int
    now::T
end

function (w::_HandedOffOffspring)(rng, ind, state)
    ind.id <= w.cases || return draw_offspring(rng, w.base, ind, state)
    from_t = _state_time(ind, w.from, w.from_key)
    isfinite(from_t) || return 0
    kernel = _calendar_scaled_kernel(get_generation_time(w.kernel, ind), w.calendar, from_t)
    n = draw_offspring(rng, w.base, ind, state)
    counts = n isa Integer ? [Int(n)] : n
    counts isa Vector{Int} || throw(
        ArgumentError(
            "starting from counts needs an offspring law that draws a number of " *
                "contacts per case (or per type), not $(typeof(n))"
        )
    )
    later = [typeof(from_t)[] for _ in counts]
    for (type, count) in enumerate(counts), _ in 1:count
        t = _window_infection_time(kernel, from_t, rng)
        t > w.now && push!(later[type], t - from_t)
    end
    return length(later) == 1 ? OffspringTimes(only(later)) : _TypedOffsets(later)
end

# The columns of the observed cases, validated and converted: infection times,
# the position of the infector of each case (0 for none), and the optional onset
# and isolation times (`NaN` and `Inf` where absent).
function _read_observed_cases(cases::AbstractDataFrame, process::BranchingProcess)
    names_ = Set(propertynames(cases))
    :infection_time in names_ || throw(
        ArgumentError("cases needs an `infection_time` column")
    )
    unknown = setdiff(
        names_, (:id, :parent_id, :infection_time, :onset_time, :isolation_time, :type, :window)
    )
    isempty(unknown) || throw(
        ArgumentError(
            "cases has unrecognised columns $(sort!(collect(unknown))); the columns " *
                "read are id, parent_id, infection_time, onset_time, isolation_time, " *
                "type and window"
        )
    )
    n = nrow(cases)
    n > 0 || throw(ArgumentError("cases has no rows"))
    labels = :id in names_ ? collect(cases.id) : collect(1:n)
    allunique(labels) || throw(ArgumentError("the `id` column must hold distinct values"))
    position = Dict(label => i for (i, label) in enumerate(labels))
    inf = _required_times(cases.infection_time, "infection_time")
    parent = zeros(Int, n)
    if :parent_id in names_
        for (i, p) in enumerate(cases.parent_id)
            ismissing(p) && continue
            haskey(position, p) || throw(
                ArgumentError("case $(labels[i]) names an infector, $p, that is not in cases")
            )
            parent[i] = position[p]
        end
    end
    for i in 1:n
        parent[i] == 0 && continue
        parent[i] == i && throw(ArgumentError("case $(labels[i]) is its own infector"))
        inf[parent[i]] <= inf[i] || throw(
            ArgumentError(
                "case $(labels[i]) is infected before its infector, $(labels[parent[i]])"
            )
        )
    end
    onset = _optional_times(cases, :onset_time, NaN)
    isolation = _optional_times(cases, :isolation_time, Inf)
    for i in 1:n
        parent[i] == 0 && continue
        inf[i] <= isolation[parent[i]] || throw(
            ArgumentError(
                "case $(labels[i]) is infected after its infector, $(labels[parent[i]]), " *
                    "was isolated"
            )
        )
    end
    type = _observed_types(cases, names_, process)
    window = _observed_windows(cases, names_, process, parent)
    return (; inf, parent, onset, isolation, type, window, has_onset = :onset_time in names_)
end

# The type of each case, from a `type` column of type numbers (or of the
# process's type labels). Needed only where the process has several types.
function _observed_types(cases, names_, process)
    n = nrow(cases)
    nt = process.n_types
    if !(:type in names_)
        nt == 1 || throw(
            ArgumentError("the process has $nt types, so cases needs a `type` column")
        )
        return ones(Int, n)
    end
    labels = process.type_labels
    return map(cases.type) do t
        ismissing(t) && throw(ArgumentError("`type` must not have missing values"))
        k = if t isa Integer
            Int(t)
        elseif labels isa AbstractVector
            something(findfirst(==(string(t)), labels), 0)
        else
            0
        end
        1 <= k <= nt || throw(
            ArgumentError(
                "`type` has the value $(repr(t)), which is not one of the $nt types" *
                    (labels isa AbstractVector ? " ($(join(labels, ", ")))" : "")
            )
        )
        k
    end
end

# The window each case with a known infector was made on, from a `window`
# column of window names or positions. Needed only where the process has
# several windows: which one made each observed contact is otherwise unknown.
# A case without an infector has none, so a missing entry there is allowed.
function _observed_windows(cases, names_, process, parent)
    n = nrow(cases)
    windows = process.infectiousness
    if !(:window in names_)
        length(windows) == 1 || any(!=(0), parent) && throw(
            ArgumentError(
                "the process has $(length(windows)) windows, so cases needs a `window` " *
                    "column naming the window that made each case with a `parent_id`"
            )
        )
        return ones(Int, n)
    end
    names = [w.name for w in windows]
    return map(1:n) do i
        v = cases.window[i]
        if ismissing(v)
            parent[i] == 0 || throw(
                ArgumentError("`window` is missing for a case that names an infector")
            )
            return 1
        end
        k = v isa Integer ? Int(v) : something(findfirst(==(Symbol(v)), names), 0)
        1 <= k <= length(windows) || throw(
            ArgumentError(
                "`window` has the value $(repr(v)), which is not one of the windows " *
                    "$(join(repr.(names), ", ")) or a position in 1:$(length(windows))"
            )
        )
        k
    end
end

function _required_times(column, name)
    any(ismissing, column) && throw(ArgumentError("`$name` must not have missing values"))
    times = Float64.(column)
    all(isfinite, times) || throw(ArgumentError("`$name` must be finite"))
    return times
end

function _optional_times(cases, name, absent)
    name in propertynames(cases) || return fill(absent, nrow(cases))
    return Float64[ismissing(t) ? absent : Float64(t) for t in cases[!, name]]
end

# Generation and chain of each case, taken from its infector, which is earlier
# in time. Cases are visited in order of infection time, so an infector is
# always done before the cases it infected, whatever the row order.
function _generations(parent, inf)
    n = length(parent)
    generation = zeros(Int, n)
    chain = collect(1:n)
    for i in sortperm(inf)
        parent[i] == 0 && continue
        generation[i] = generation[parent[i]] + 1
        chain[i] = chain[parent[i]]
    end
    return generation, chain
end

# A case listed without an onset had none by `now`: it is either asymptomatic
# or its incubation period ends after `now`. The attributes are drawn again
# until one of those holds. This conditions the incubation period on the
# observation for any form the model gives it. The asymptomatic fraction is
# weighted by how likely each kind of case is to show no onset by `now`.
function _redraw_until_no_onset_by!(ind, state, now)
    haskey(ind.state, :incubation_period) || return nothing
    for _ in 1:_MAX_CONDITIONING_ATTEMPTS
        no_onset_yet(ind) = get(ind.state, :asymptomatic, false)::Bool ||
            ind.infection_time + _state_real(ind.state, :incubation_period, NaN) > now
        no_onset_yet(ind) && return nothing
        # Clear the flag from the previous draw. Otherwise a symptomatic case
        # stays symptomatic and a redraw can never be asymptomatic.
        delete!(ind.state, :asymptomatic)
        _apply_attributes!(state.attributes, state.rng, ind)
    end
    throw(
        ArgumentError(
            "case $(ind.id) has no onset by time $now, which is implausible under " *
                "the model: its incubation period gave no onset after that time in " *
                "$_MAX_CONDITIONING_ATTEMPTS attempts. Check `onset_time`, or use an " *
                "incubation period that allows it"
        )
    )
end

_observed_offspring(w, known, cutoff, now) = _ObservedOffspring(
    w.offspring, w.kernel, w.from, w.from_key, w.calendar, known, cutoff, now
)

function _initialise_observed(
        process::BranchingProcess, cases::AbstractDataFrame;
        interventions, attributes, progression, recorder, now, rng,
        window_offspring = _observed_offspring,
        draw_unlisted_onset! = _redraw_until_no_onset_by!
    )
    isempty(process.introductions) || throw(
        ArgumentError(
            "starting from observed cases does not apply `introductions`: " *
                "build the process without them"
        )
    )
    validate_process_windows(process, progression)
    _check_population(process)
    obs = _read_observed_cases(cases, process)
    n = length(obs.inf)
    now_ = now === nothing ? maximum(obs.inf) : Float64(now)
    maximum(obs.inf) <= now_ || throw(
        ArgumentError("`now` ($now_) is before the latest infection in cases")
    )
    state = new_state(process, progression, attributes, rng; interventions)
    T = _timetype(state)
    generation, chain = _generations(obs.parent, obs.inf)
    for i in 1:n
        # A case with a listed onset is symptomatic. The flag is set before the
        # attributes run because traits drawn from `:asymptomatic` read it.
        listed = !isnan(obs.onset[i])
        prepare = listed ? (ind -> (ind.state[:asymptomatic] = false)) : _no_prepare
        ind = _create_individual(
            state, obs.parent[i], chain[i], i, obs.inf[i]; prepare,
            type_idx = process.n_types > 1 ? obs.type[i] : NoTypeLabels()
        )
        if obs.parent[i] != 0 && _limits_tracing(process.infectiousness[obs.window[i]])
            ind.state[:_window] = obs.window[i]
            ind.state[:_named] = true
        end
        ind.generation = generation[i]
        if listed
            ind.state[:incubation_period] = T(obs.onset[i] - obs.inf[i])
        elseif obs.has_onset
            draw_unlisted_onset!(ind, state, now_)
        end
        isfinite(obs.isolation[i]) &&
            set_isolated!(ind, obs.isolation[i]; release_time = Inf)
        _initialise!(interventions, ind, state)
        push!(state.individuals, ind)
    end
    nt = process.n_types
    nw = length(process.infectiousness)
    known = [[zeros(Int, nt) for _ in 1:n] for _ in 1:nw]
    for i in 1:n
        obs.parent[i] == 0 && continue
        push!(state.individuals[obs.parent[i]].secondary_case_ids, i)
        known[obs.window[i]][obs.parent[i]][obs.type[i]] += 1
    end
    _validate_required_fields(first(state.individuals), interventions)
    if any(t -> !isempty(required_fields(t)), progression)
        _validate_required_fields(
            _transition_probe(first(state.individuals), progression, state), progression
        )
    end
    state.active_ids = collect(1:n)
    state.cumulative_cases = 0
    fill!(state.group_cases, 0)

    windows = map(enumerate(process.infectiousness)) do (k, w)
        observed = window_offspring(w, known[k], T.(obs.isolation), T(now_))
        Infectiousness(
            observed, w.from, w.from_key, w.until, w.kernel, w.calendar, w.name,
            w.contacts_from, w.traceable
        )
    end |> Tuple
    tree = _take_tree(
        T, n, map(w -> w.until, windows), map(_limits_tracing, windows),
        map(w -> Float64(w.traceable), windows)
    )
    routes = ntuple(
        k -> RaceRoute(_offspring_window(windows[k]), _Offspring(windows[k], k, tree, nt)),
        length(windows)
    )
    ivs = isempty(interventions) ? () : interventions
    extinct = _sellke_race!(
        state, tree, rng;
        seeding = RaceSeeding((best, _, _) -> copyto!(best, T.(obs.inf))), routes,
        interventions = ivs,
        contacts = _offspring_contacts(windows, ivs),
        risks = transmission_risks(process), recorder, max_time = T(now_)
    )
    state.continuation === nothing && _return_pooled!(tree)
    _reconcile_sellke_bookkeeping!(state, extinct)
    # The race settles every observed case as a seed. Those with a known
    # infector are not index cases.
    for i in 1:n
        obs.parent[i] == 0 || (state.individuals[i].state[:index] = false)
    end
    return state
end

# The hosts named in a table of observed cases of a model over a fixed
# population, with infection, infector (0 for none), onset and isolation times.
function _read_observed_hosts(cases::AbstractDataFrame, n::Integer)
    names_ = Set(propertynames(cases))
    (:id in names_ && :infection_time in names_) || throw(
        ArgumentError(
            "cases needs an `id` column of host numbers (in 1:$n) and an " *
                "`infection_time` column for a model over a fixed population"
        )
    )
    unknown = setdiff(names_, (:id, :infection_time, :parent_id, :onset_time, :isolation_time))
    isempty(unknown) || throw(
        ArgumentError(
            "cases has columns $(sort!(collect(unknown))) that a model over a fixed " *
                "population does not read; the columns read are id, parent_id, " *
                "infection_time, onset_time and isolation_time"
        )
    )
    nrow(cases) > 0 || throw(ArgumentError("cases has no rows"))
    any(ismissing, cases.id) && throw(ArgumentError("`id` must not have missing values"))
    all(i -> i isa Integer, cases.id) || throw(
        ArgumentError("`id` must be the host numbers, integers in 1:$n")
    )
    ids = collect(Int, cases.id)
    inf = _required_times(cases.infection_time, "infection_time")
    position = Dict(id => i for (i, id) in enumerate(ids))
    parent = zeros(Int, length(ids))
    if :parent_id in names_
        for (i, p) in enumerate(cases.parent_id)
            ismissing(p) && continue
            haskey(position, p) || throw(
                ArgumentError("host $(ids[i]) names an infector, $p, that is not in cases")
            )
            parent[i] = position[p]
        end
    end
    onset = _optional_times(cases, :onset_time, NaN)
    isolation = _optional_times(cases, :isolation_time, Inf)
    for i in eachindex(ids)
        parent[i] == 0 && continue
        inf[parent[i]] < inf[i] || throw(
            ArgumentError(
                "host $(ids[i]) is not infected after its infector, $(ids[parent[i]])"
            )
        )
        inf[i] <= isolation[parent[i]] || throw(
            ArgumentError(
                "host $(ids[i]) is infected after its infector, $(ids[parent[i]]), " *
                    "was isolated"
            )
        )
    end
    return (; ids, inf, parent, onset, isolation, has_onset = :onset_time in names_)
end

# Sets the listed onset and isolation of a seeded host as it is infected.
struct _ObservedTimes <: AbstractIntervention
    onset::Dict{Int, Float64}
    isolation::Dict{Int, Float64}
end

function on_infection_settled!(iv::_ObservedTimes, ind, state, rng)
    if haskey(iv.onset, ind.id)
        ind.state[:asymptomatic] = false
        ind.state[:incubation_period] = typeof(ind.infection_time)(
            iv.onset[ind.id] - ind.infection_time
        )
    end
    haskey(iv.isolation, ind.id) && set_isolated!(ind, iv.isolation[ind.id]; release_time = Inf)
    return nothing
end

infectious_removal_time(iv::_ObservedTimes, ind::Individual) = get(iv.isolation, ind.id, Inf)

# A model over a fixed population has named hosts, so the table seeds them: each
# host in `cases` is infected at its listed time, and the model draws what
# follows from them up to `now`, keeping the draw only if no other host is
# infected and, where the table has an `onset_time` column, no host listed
# without one has had symptoms by `now`.
function _initialise_observed_hosts(
        process::TransmissionModel, cases::AbstractDataFrame;
        interventions, attributes, progression, recorder, now, rng
    )
    obs = _read_observed_hosts(cases, host_count(process))
    ids, times = obs.ids, obs.inf
    any(!=(0), obs.parent) && !offspring_law_unchanged(attributes) && throw(
        ArgumentError(
            "cases names infectors, but the model draws the infectiousness of each " *
                "host, which those infectors' offspring would be evidence about; " *
                "leave out `parent_id` or the infectiousness draw"
        )
    )
    now_ = now === nothing ? maximum(times) : Float64(now)
    maximum(times) <= now_ || throw(
        ArgumentError("`now` ($now_) is before the latest infection in cases")
    )
    opts = SimOpts(;
        initial_cases = ids, initial_times = times, max_cases = nothing,
        max_generations = nothing, max_time = now_
    )
    validate_initial_cases(process, opts)
    validate_process_windows(process, progression)
    listed = Set(ids)
    unreported = Set(ids[isnan.(obs.onset)])
    onsets = Dict(id => t for (id, t) in zip(ids, obs.onset) if !isnan(t))
    isolations = Dict(id => t for (id, t) in zip(ids, obs.isolation) if isfinite(t))
    ivs = (interventions..., _ObservedTimes(onsets, isolations))
    consistent(ind) = !get(ind.state, :infected, false) ||
        (
        ind.id in listed && !(
            obs.has_onset && ind.id in unreported &&
                get(ind.state, :onset_time, NaN) <= now_
        )
    )
    for _ in 1:_MAX_CONDITIONING_ATTEMPTS
        state = simulate_once(
            process, opts; interventions = ivs, attributes, progression,
            observation = NoObservation(), recorder, rng
        )
        all(consistent, individuals(state)) || continue
        generation, chain = _generations(obs.parent, times)
        for (i, id) in enumerate(ids)
            obs.parent[i] == 0 && continue
            ind = individuals(state)[id]
            infector = individuals(state)[ids[obs.parent[i]]]
            ind.parent_id = infector.id
            ind.generation = generation[i]
            ind.chain_id = individuals(state)[ids[chain[i]]].chain_id
            ind.state[:index] = false
            push!(infector.secondary_case_ids, id)
        end
        return state
    end
    throw(
        ArgumentError(
            "every one of $_MAX_CONDITIONING_ATTEMPTS draws up to time $now_ was " *
                "inconsistent with `cases`, so the table is implausible under the model"
        )
    )
end

function _initialise_observed(process::FixedPopulationProcess, cases::AbstractDataFrame; kwargs...)
    return _initialise_observed_hosts(process, cases; kwargs...)
end

function _initialise_observed(process::TransmissionModel, cases::AbstractDataFrame; kwargs...)
    throw(
        ArgumentError(
            "starting from observed cases is not supported for a $(nameof(typeof(process)))"
        )
    )
end

"""
    state_from_cases(model, cases::AbstractDataFrame; now = nothing, rng = Random.default_rng())

Build the [`SimulationState`](@ref) of an outbreak that has already started,
from a table of the cases observed so far. Continue it with
`simulate(model, state; max_time)`, which draws the infections still to come
from the cases already there. This gives a short-term projection, or the
probability that an outbreak is over under interventions with no closed form.

`cases` has one row per case, with these columns:

- `infection_time` (required): when the case was infected, in the units of the
  delays of the model.
- `id`: a label for each case, distinct across rows. Row numbers are used when
  there is none.
- `parent_id`: the `id` of the case that infected this one, `missing` if
  unknown. A case whose infector is not known is treated as an index case. The
  offspring of an infector are counted from these rows.
- `onset_time`: when symptoms began, `missing` if they have not. It is used in
  place of the drawn incubation period, so a model that times its contacts or
  interventions from onset uses the observed one. A case without one has its
  incubation period drawn conditioned on onset after `now`, or on being
  asymptomatic where the model allows it. Without an `onset_time` column, no
  case is conditioned this way.
- `isolation_time`: when the case was isolated, `missing` if it has not been.
  The case infects no one from then on, so a case infected after the isolation
  time of its infector is an error.
- `type`: the type of the case, as a type number or, where the process has type
  labels, a label. Needed when the process has several types.
- `window`: the [`Infectiousness`](@ref) window, by `name` or position, that made
  a case with a `parent_id`. Needed when the process has several windows.

`now` is the time of the data, defaulting to the latest `infection_time`, and
no case may be infected after it. The state is the outbreak at `now`: every
contact the table lists stands, and the model draws any others that the cases
make after `now`.

For each observed case, the model draws its offspring and their times and
keeps the draw only if exactly as many contacts fall by `now` as the table has
rows naming the case as their infector. This is the offspring law conditioned
on the cases seen. Later contacts are drawn from that draw. An old case with
no known offspring therefore has few left, and an isolated case has none after
its isolation time. Interventions in the model that would have isolated or
traced a case before `now` apply to it as to any case, and are not conditioned
on the observed data.

A [`BranchingProcess`](@ref) is supported, bare or inside a [`ModelSpec`](@ref),
with any number of windows and types, and its offspring must draw a number of
contacts (per type, for a multi-type process) rather than their times. A
process with `introductions` is refused. The contacts of each window and type
are conditioned separately, on the rows that name that window and type.
Listed offspring that the model makes very unlikely, such as many more than
the offspring law readily gives, raise an `ArgumentError` after 100,000
rejected draws. Natural-history draws for which the table gives no value, such
as the onset of
a case with no `onset_time`, are made from the model as usual.

```julia
using EpiBranch, Distributions, DataFrames, Random

model = BranchingProcess(Poisson(1.5), Gamma(2.5, 2.0))
cases = DataFrame(
    id = 1:4, parent_id = [missing, 1, 1, 2],
    infection_time = [0.0, 3.1, 4.6, 7.2],
)
state = state_from_cases(model, cases; rng = Xoshiro(1))
simulate(model, state; max_time = 21.0)
```

For a model over a fixed population ([`HomogeneousProcess`](@ref),
[`MixingProcess`](@ref), [`NetworkProcess`](@ref), [`HouseholdProcess`](@ref) and
[`RoutedNetwork`](@ref)), `cases` has an `id` column naming the hosts, by their
numbers in the population, and an `infection_time` column. Each named host is
infected at its time as a chosen `initial_cases` host is, and the model draws
the rest of the outbreak from them, up to `now`. The table is taken to list
every host infected by `now`: draws with any other host infected are rejected.
After 100,000 rejections `ArgumentError` is thrown.

The columns `parent_id`, `onset_time` and `isolation_time` mean what they do
above. `parent_id` is recorded on the host as given, without changing who the
model infects, and must name a listed host infected earlier; a host with none
has an unknown infector among the listed hosts. A model that draws the
infectiousness of each host, which listed infectors would be evidence about,
is refused when `parent_id` is used. `onset_time` and `isolation_time` are set
on the host as fixed values, and the interventions of the model act on them
from then on, so a host isolated at `t` infects no one after `t`. With an
`onset_time` column, a host listed without one is taken to have had no onset
by `now`, and draws in which it did are rejected.

```julia
model = ModelSpec(
    HomogeneousProcess(transmission_rate = 0.5, population_size = 200);
    progression = [Transition(:recovered; rate = 0.2, terminal = true)],
)
cases = DataFrame(id = [12, 85], infection_time = [0.0, 1.5])
state = state_from_cases(model, cases; now = 3.0, rng = Xoshiro(1))
simulate(model, state; max_time = 20.0)
```
"""
function state_from_cases(
        model::TransmissionModel, cases::AbstractDataFrame;
        now::Union{Real, Nothing} = nothing, rng::AbstractRNG = Random.default_rng()
    )
    return _initialise_observed(
        model, cases; interventions = interventions(model),
        attributes = attributes(model), progression = progression(model),
        recorder = recorder(model), now, rng
    )
end

function state_from_cases(
        spec::ModelSpec, cases::AbstractDataFrame;
        now::Union{Real, Nothing} = nothing, rng::AbstractRNG = Random.default_rng()
    )
    return _initialise_observed(
        spec.process, cases; interventions = spec.interventions,
        attributes = spec.attributes, progression = spec.progression,
        recorder = spec.recorder, now, rng
    )
end

# ── Starting an individual-level run from daily counts ───────────────

# Blocks every infection before `now`.
struct _HandOff{T <: Real} <: AbstractIntervention
    now::T
end
competing_risk(h::_HandOff, parent, contact, state) =
    Risk(event_time = -Inf, block_probability = 1.0, release_time = h.now)
prevents_contact(::_HandOff) = true

function _initialise_handoff(
        process::FixedPopulationProcess, counts::AbstractVector{<:Integer};
        interventions, attributes, progression, recorder, now, rng
    )
    all(>=(0), counts) || throw(ArgumentError("daily counts must not be negative"))
    n = sum(counts)
    n > 0 || throw(ArgumentError("daily counts hold no infections"))
    n <= host_count(process) || throw(
        ArgumentError(
            "the counts hold $n infections, more than the $(host_count(process)) hosts " *
                "of the population"
        )
    )
    now_ = now === nothing ? Float64(length(counts) - 1) : Float64(now)
    length(counts) - 1 <= now_ || throw(
        ArgumentError("`now` ($now_) is before the last day of the counts, $(length(counts) - 1)")
    )
    times = reduce(vcat, [fill(Float64(d - 1), c) for (d, c) in enumerate(counts)])
    ids = _distinct_draw(rng, host_count(process), n)
    shuffle!(stream(rng, :seeds, :initial_cases), ids)
    opts = SimOpts(;
        initial_cases = ids, initial_times = times, max_cases = nothing,
        max_generations = nothing, max_time = now_
    )
    validate_initial_cases(process, opts)
    validate_process_windows(process, progression)
    return simulate_once(
        process, opts; interventions = [interventions; _HandOff(now_)], attributes,
        progression, observation = NoObservation(), recorder, rng
    )
end

function _initialise_handoff(
        process::BranchingProcess, counts::AbstractVector{<:Integer};
        interventions, attributes, progression, recorder, now, rng
    )
    all(>=(0), counts) || throw(ArgumentError("daily counts must not be negative"))
    sum(counts) > 0 || throw(ArgumentError("daily counts hold no infections"))
    now_ = now === nothing ? Float64(length(counts) - 1) : Float64(now)
    length(counts) - 1 <= now_ || throw(
        ArgumentError("`now` ($now_) is before the last day of the counts, $(length(counts) - 1)")
    )
    process.n_types == 1 || throw(
        ArgumentError("starting from counts is not supported for a multi-type process")
    )
    times = reduce(vcat, [fill(Float64(d - 1), c) for (d, c) in enumerate(counts)])
    handed_off(w, known, _, now) = _HandedOffOffspring(
        w.offspring, w.kernel, w.from, w.from_key, w.calendar, length(known), now
    )
    return _initialise_observed(
        process, DataFrame(infection_time = times); interventions, attributes,
        progression, recorder, now = now_, rng, window_offspring = handed_off,
        draw_unlisted_onset! = (_, _, _) -> nothing
    )
end

function _initialise_handoff(process::TransmissionModel, counts; kwargs...)
    throw(
        ArgumentError(
            "starting from counts is not supported for a $(nameof(typeof(process)))"
        )
    )
end

"""
    state_from_cases(model, counts::AbstractVector{<:Integer}; now = length(counts) - 1,
                     rng = Random.default_rng())
    state_from_cases(model, counts::CountSimulationState; now = counts.day,
                     rng = Random.default_rng())

Build the [`SimulationState`](@ref) of an individual-level `model` from daily
infection counts (from day 0) or a [`CountSimulationState`](@ref), to continue
with `simulate(model, state; max_time)`.

On a fixed-population model each infection goes to a random host, infected at
the start of its day, and no one is infected between then and `now`. After
`now` each host transmits according to the time since its own infection. On a
[`BranchingProcess`](@ref) each infection is an index case and only its contacts
after `now` are kept. Multi-type processes and other models are not supported.

```julia
using EpiBranch, Distributions, Random

model = ModelSpec(
    HomogeneousProcess(transmission_rate = 0.3, population_size = 1000);
    progression = [Transition(:recovered; from = :infection, delay = Gamma(4, 1), terminal = true)],
)
state = state_from_cases(model, [10, 14, 20, 31]; rng = Xoshiro(1))
simulate(model, state; max_time = 15.0)
```
"""
function state_from_cases(
        model::TransmissionModel, counts::AbstractVector{<:Integer};
        now::Union{Real, Nothing} = nothing, rng::AbstractRNG = Random.default_rng()
    )
    return _initialise_handoff(
        model, counts; interventions = interventions(model),
        attributes = attributes(model), progression = progression(model),
        recorder = recorder(model), now, rng
    )
end

function state_from_cases(
        spec::ModelSpec, counts::AbstractVector{<:Integer};
        now::Union{Real, Nothing} = nothing, rng::AbstractRNG = Random.default_rng()
    )
    return _initialise_handoff(
        spec.process, counts; interventions = spec.interventions,
        attributes = spec.attributes, progression = spec.progression,
        recorder = spec.recorder, now, rng
    )
end
