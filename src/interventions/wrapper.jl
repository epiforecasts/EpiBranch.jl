"""
    InterventionWrapper <: AbstractIntervention

An intervention that modifies another intervention, such as [`Scheduled`](@ref)
(when it may act) or [`CapacityConstrained`](@ref) (how many it may reach). A
subtype gives its wrapped intervention through
[`wrapped_intervention`](@ref EpiBranch.wrapped_intervention), whose default reads an
`intervention` field, and
inherits plain delegation of every hook and overrides only the hooks it
restricts. `trace_contacts!` and `keep_active` forward to the wrapped
intervention unless the wrapper restricts them. A wrapper that restricts tracing
defines both the four- and the five-argument `trace_contacts!`, because the
continuous-time race calls the five-argument form. A wrapper that restricts the
actions admitted defines [`admit_actions!`](@ref EpiBranch.admit_actions!).

A wrapper written outside the package declares through
[`may_lapse`](@ref EpiBranch.may_lapse) whether its block can later be lifted.
"""
abstract type InterventionWrapper <: AbstractIntervention end

"""
    wrapped_intervention(wrapper) -> AbstractIntervention

The intervention that `wrapper` wraps. The default returns the `intervention`
field; a wrapper that stores it under another name defines a method.
"""
wrapped_intervention(w::InterventionWrapper) = w.intervention
trait_components(w::InterventionWrapper) = (wrapped_intervention(w),)

initialise_individual!(w::InterventionWrapper, ind, state) = initialise_individual!(wrapped_intervention(w), ind, state)
initialise_episode!(w::InterventionWrapper, ind, state) = initialise_episode!(wrapped_intervention(w), ind, state)
resolve_individual!(w::InterventionWrapper, ind, state) = resolve_individual!(wrapped_intervention(w), ind, state)
competing_risk(w::InterventionWrapper, parent, contact, state) = competing_risk(wrapped_intervention(w), parent, contact, state)
is_active(w::InterventionWrapper, state::SimulationState) = is_active(wrapped_intervention(w), state)
required_fields(w::InterventionWrapper) = required_fields(wrapped_intervention(w))
intervention_time(w::InterventionWrapper, ind::Individual) = intervention_time(wrapped_intervention(w), ind)
reset!(w::InterventionWrapper, ind::Individual) = reset!(wrapped_intervention(w), ind)
function infectious_removal_time(w::InterventionWrapper, ind::Individual)
    t = infectious_removal_time(wrapped_intervention(w), ind)
    isempty(removal_gap_host_times(w)) || return t
    isone(removal_block_probability(wrapped_intervention(w))) || return t
    # A stretch with its own release is still read by the per-contact risk,
    # which re-checks the wrapper's gate at every proposal and already honours
    # a block the wrapper later withdraws; narrowing the window for it here
    # would turn a removal due to lapse into one that never does. Only a
    # stretch with no release, standing on the wrapped intervention's own
    # terms, needs the window closed here, since nothing is left to hand the
    # host back.
    for key in removal_gap_host_times(wrapped_intervention(w))
        t = min(t, permanent_removal_time(ind, key))
    end
    return t
end
traces_contacts(w::InterventionWrapper) = traces_contacts(wrapped_intervention(w))
# A wrapper that defines the hooks itself is read from its own methods, like any
# other intervention. One that defines none takes the traits of the wrapped
# intervention, because the methods that run are those of the wrapped
# intervention. `has_competing_risk` is `true` because the hook is forwarded.
function time_aware(w::InterventionWrapper)
    return _stored_traits(typeof(w)).time_aware || time_aware(wrapped_intervention(w))
end
function resolves_under_capacity(w::InterventionWrapper)
    return _stored_traits(typeof(w)).resolves_under_capacity ||
        resolves_under_capacity(wrapped_intervention(w))
end
function discovers_actions(w::InterventionWrapper)
    return _stored_traits(typeof(w)).discovers_actions || discovers_actions(wrapped_intervention(w))
end
has_competing_risk(::InterventionWrapper) = true
# A wrapper that offers itself candidates (its own `intervention_actions`, or a
# `discovers_actions` override) answers for itself. Otherwise the wrapped
# intervention answers. A capacity wrapper inside `Scheduled` or `OnRoutes`
# still answers for itself.
function proposes_actions(w::InterventionWrapper)
    acts_on_population(w) && return false
    return discovers_actions(w) || proposes_actions(wrapped_intervention(w))
end
traces_source(w::InterventionWrapper) = traces_source(wrapped_intervention(w))
removes_source(w::InterventionWrapper) = removes_source(wrapped_intervention(w))
function on_infection_settled!(w::InterventionWrapper, ind, state, rng)
    return on_infection_settled!(wrapped_intervention(w), ind, state, rng)
end
function on_late_trace!(w::InterventionWrapper, ind, state)
    return on_late_trace!(wrapped_intervention(w), ind, state)
end
standing_effect(w::InterventionWrapper, ind) = standing_effect(wrapped_intervention(w), ind)
function reinstate_effect!(w::InterventionWrapper, ind, state, effect)
    return reinstate_effect!(wrapped_intervention(w), ind, state, effect)
end

# A late trace under a wrapper that may refuse what the trace moves the
# wrapped intervention's effect to. `refuse!` undoes the effect where the
# wrapper does not admit it, and what stood before is then put back. An effect
# the wrapped intervention cannot hand over to be put back is left alone.
function _late_trace_or_keep!(forward, refuse!, w::InterventionWrapper, ind, state)
    inner = wrapped_intervention(w)
    standing = standing_effect(inner, ind)
    standing === nothing && isfinite(intervention_time(inner, ind)) && return nothing
    forward()
    refuse!()
    standing === nothing && return nothing
    isfinite(intervention_time(inner, ind)) || reinstate_effect!(w, ind, state, standing)
    return nothing
end
function trace_contacts!(w::InterventionWrapper, state, infector, contacts)
    return trace_contacts!(wrapped_intervention(w), state, infector, contacts)
end
function trace_contacts!(w::InterventionWrapper, state, infector, contacts, not_before)
    return trace_contacts!(wrapped_intervention(w), state, infector, contacts, not_before)
end
function keep_active(w::InterventionWrapper, state, targets, is_new)
    return keep_active(wrapped_intervention(w), state, targets, is_new)
end

"""
    admit_actions!(intervention, state, actions, admitter = intervention)

Admit the `actions` that `intervention` proposed. `admitter` is the
intervention they were first offered to. An `InterventionWrapper` passes every
action through to the intervention it wraps. A wrapper that restricts the
admitted actions defines a method and passes on those it accepts.
"""
function admit_actions!(w::InterventionWrapper, state, actions, admitter = w)
    return admit_actions!(wrapped_intervention(w), state, actions, admitter)
end

binding_release(w::InterventionWrapper) = binding_release(wrapped_intervention(w))
risk_applies(w::InterventionWrapper, route) = risk_applies(wrapped_intervention(w), route)

# Read through any wrapper, so `CapacityConstrained` composes with `Scheduled`
# in either order.
capacity_key(w::InterventionWrapper) = capacity_key(wrapped_intervention(w))
capacity_time_key(w::InterventionWrapper) = capacity_time_key(wrapped_intervention(w))
held_until(w::InterventionWrapper, ind) = held_until(wrapped_intervention(w), ind)
held_for(w::InterventionWrapper, action) = held_for(wrapped_intervention(w), action)
intervention_actions(w::InterventionWrapper, state, candidates) = intervention_actions(wrapped_intervention(w), state, candidates)
may_revise(w::InterventionWrapper, prior, new) = may_revise(wrapped_intervention(w), prior, new)
acts_on_population(w::InterventionWrapper) = acts_on_population(wrapped_intervention(w))
offers_when_due(w::InterventionWrapper) = offers_when_due(wrapped_intervention(w))
needs_contacts(w::InterventionWrapper) = needs_contacts(wrapped_intervention(w))
persistent_competing_risks(w::InterventionWrapper) = persistent_competing_risks(wrapped_intervention(w))
may_lapse(w::InterventionWrapper) = may_lapse(wrapped_intervention(w))
_triggers_of(w::InterventionWrapper) = _triggers_of(wrapped_intervention(w))
standing_block(w::InterventionWrapper) = standing_block(wrapped_intervention(w))
prevents_contact(w::InterventionWrapper) = prevents_contact(wrapped_intervention(w))
susceptibility_host_times(w::InterventionWrapper) = susceptibility_host_times(wrapped_intervention(w))
susceptibility_components(w::InterventionWrapper, host) = susceptibility_components(wrapped_intervention(w), host)
infectiousness_scaling(w::InterventionWrapper, host) = infectiousness_scaling(wrapped_intervention(w), host)
_innermost(w::InterventionWrapper) = _innermost(wrapped_intervention(w))
action_candidates(w::InterventionWrapper, state, current, traced, is_pending, members, contacts) =
    action_candidates(wrapped_intervention(w), state, current, traced, is_pending, members, contacts)
# A wrapper that can withdraw the inner block part-way through a stretch
# already recorded cannot have those stretches read back: one per-host record
# says nothing about when the gating closed. Such a wrapper (a lapsing
# `Scheduled`) declares none and narrows the infectious window instead (above).
# Every other wrapper only gates who a removal reaches. A removal already
# delivered still stands, and the stretches are read back unchanged. The
# wrapped intervention determines the leak of the block.
removal_gap_host_times(w::InterventionWrapper) = removal_gap_host_times(wrapped_intervention(w))
removal_block_probability(w::InterventionWrapper) = removal_block_probability(wrapped_intervention(w))

# A wrapper that declares no key of its own (the default above, or one that
# only sometimes forwards, such as a lapsing `Scheduled`) is the one case
# `removal_gap_host_times` leaves silent on purpose: whatever the intervention
# it holds would have named, or already counts as withdrawn further down, is
# withdrawn here too, so the gap stays unnamed without looking forgotten. A
# key the wrapper forwards stays named rather than withdrawn, but the wrapped
# intervention's withdrawals (declared for reasons of its own, such as
# `ContactTracing`'s shared history) still need to reach the model: forwarding
# one key is no reason to drop another.
function removal_gap_host_times_withdrawn(w::InterventionWrapper)
    named = removal_gap_host_times(w)
    inner_withdrawn = removal_gap_host_times_withdrawn(wrapped_intervention(w))
    isempty(named) || return Tuple(setdiff(inner_withdrawn, named))
    inner_named = removal_gap_host_times(wrapped_intervention(w))
    return Tuple(union(inner_withdrawn, inner_named))
end

"""
    gates_on_population_clock(intervention) -> Bool

For extension authors: whether the effect of this intervention depends on the
clock or case count of the population, as [`Scheduled`](@ref) does through its
start condition, [`CapacityConstrained`](@ref) through its budget per
period and [`HeldCapacity`](@ref) through its cap on places held at once. A
model with no such clock, such as the branching process over households,
refuses an intervention that answers `true`. The default is `true`; a type
that uses neither declares `gates_on_population_clock(::T) = false`, as
[`Isolation`](@ref), the tracing interventions and the vaccinations do.
A wrapper written outside the package should forward the answer for the wrapped
intervention, as every `InterventionWrapper` here does. The answer is then
found through any nesting.
"""
gates_on_population_clock(::AbstractIntervention) = true
gates_on_population_clock(::Isolation) = false
gates_on_population_clock(::_Tracing) = false
gates_on_population_clock(::AbstractVaccination) = false
gates_on_population_clock(w::InterventionWrapper) = gates_on_population_clock(wrapped_intervention(w))
