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
    # The infector settled before `case` was infected. Its interventions
    # were resolved without this trace.
    _each(interventions) do intervention
        on_late_trace!(intervention, infector, state)
        return nothing
    end
    # Compare the times, because `FlagOnly` moves an isolation without removing.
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
