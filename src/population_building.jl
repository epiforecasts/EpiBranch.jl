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

Each person starts with the given `infection_time`: `NaN` by default, because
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
integrality, because a `Distribution`'s support cannot be checked upfront in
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
