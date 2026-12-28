"""
Parent type of all interventions: [`Isolation`](@ref),
[`ContactTracing`](@ref), [`RingVaccination`](@ref),
[`MassVaccination`](@ref) and [`GroupVaccination`](@ref). Wrap one in
[`Scheduled`](@ref) to start or stop it at a given time or case count, or in
[`CapacityConstrained`](@ref) to limit how many people it can reach, per
period or in total.
Pass a vector of them as `interventions` to [`ModelSpec`](@ref).

Measures that limit the number of secondary cases directly (a cap per case, a
limit on gathering size) are written as an offspring distribution that depends
on the simulation state, passed to [`BranchingProcess`](@ref).

For extension authors: a new intervention is a subtype that defines one or
more of [`initialise_individual!`](@ref EpiBranch.initialise_individual!),
[`resolve_individual!`](@ref EpiBranch.resolve_individual!),
[`trace_contacts!`](@ref EpiBranch.trace_contacts!),
[`intervention_actions`](@ref EpiBranch.intervention_actions) and
[`competing_risk`](@ref EpiBranch.competing_risk). To work with `Scheduled`
it also defines [`intervention_time`](@ref EpiBranch.intervention_time) and
[`reset!`](@ref EpiBranch.reset!), whose defaults (`-Inf` and doing nothing)
suit an intervention that always acts immediately. See the Extending EpiBranch
guide.
"""
abstract type AbstractIntervention end

"""Record this intervention's starting information on a person when they
enter the simulation (for example "not yet isolated"). Default: does nothing.

Called once per person, not again on a reinfection. State set here, such as a
quarantine, belongs to the time the person spends in the population and stays
in place. State that belongs to one infection is set in
[`initialise_episode!`](@ref EpiBranch.initialise_episode!)."""
initialise_individual!(::AbstractIntervention, individual, state) = nothing

"""
    initialise_episode!(intervention, individual, state)

Refresh the state an intervention keeps for one infection episode, for example
`Isolation`'s `:test_positive`. Default: does nothing.

Called before [`resolve_individual!`](@ref) on a case settling a new episode
after a reinfection, so a per-episode draw is fresh rather than left over from
the earlier episode. Anything standing on the person that does not belong to
the earlier episode, such as a quarantine imposed while they were susceptible,
is left alone.
"""
initialise_episode!(::AbstractIntervention, individual, state) = nothing

"""
    resolve_individual!(intervention, case, state)

Decide what the intervention does to a case before it transmits, for example
when it is isolated. Default: does nothing.

The simulation calls it once for each infection, as the case is settled:
after its infection time is fixed and its clinical transitions have run, and
before it infects anyone. It is never called on an uninfected individual.
While it runs,
`state.max_infection_time` is the case's infection time,
`state.current_generation` is the case's generation and
`state.cumulative_cases` counts the case and every case settled before it. A
[`Scheduled`](@ref) gate is evaluated against these values. Cases are
settled in order of infection time.
"""
resolve_individual!(::AbstractIntervention, individual, state) = nothing

"""
    trace_contacts!(intervention, state, infector, contacts[, not_before])

Act on the `contacts` that `infector` reached and that it can still affect.
Default: no-op, except that an [`InterventionWrapper`](@ref
EpiBranch.InterventionWrapper) passes either form to the intervention it wraps.
A wrapper that restricts tracing defines both the four- and the five-argument
method.

The simulation calls it once per case, as the case is settled and before any
of these contacts is decided infected or not, and before any intervention's
[`intervention_actions`](@ref) for the same case, with the contacts not yet
settled. While it runs, `state.max_infection_time` is the infector's infection
time, as in [`resolve_individual!`](@ref). A contact several cases reached is
passed to each of them.

`not_before[i]`, when given, is the earliest time `contacts[i]` can be sought:
when that person became a contact of `infector`. A contact met only at a
funeral cannot be traced before the funeral, while a household member is a
contact from the start and has `not_before = -Inf`. On `RoutedNetwork` it is the
time of the linking route's `contacts_from` state. The race calls this method
whenever the model yields `(id, time)` contacts and the four-argument method
otherwise; by default the five-argument method calls the four-argument one, so
an intervention that does not time its action from the contact need not
handle it.

Contacts are collected only once some intervention in the stack returns
`true` from [`traces_contacts`](@ref EpiBranch.traces_contacts). Once they
are, this method is called on every intervention, so declaring `false` keeps
the walk from starting but does not keep this method dormant in a stack that
holds something which does trace.

The simulation also calls it a second time per case, for an intervention
declaring [`traces_source`](@ref EpiBranch.traces_source): once with `infector`
the case itself and `contacts` its own infector, the single-element collection
`(source,)`, so a backward-tracing intervention such as [`SourceTracing`](@ref)
can act on the person who infected this case rather than the people it
infected. An index case or a community introduction has no infector, so this
second call is skipped for it.

A backward-tracing intervention still receives the *first*, forward call too,
with `case`'s real contacts: declaring `traces_source` only adds the second
call, it does not withdraw the intervention from the first. Check that the
`contacts` offered actually is `case`'s own infector, for example
`only(contacts).id == case.parent_id`, before acting, so that call is a no-op
on a stack's ordinary forward round; [`SourceTracing`](@ref) does this.
"""
trace_contacts!(::AbstractIntervention, state, infector, contacts) = nothing
function trace_contacts!(iv::AbstractIntervention, state, infector, contacts, not_before)
    return trace_contacts!(iv, state, infector, contacts)
end

"""
    traces_contacts(intervention) -> Bool

Whether `intervention` implements [`trace_contacts!`](@ref
EpiBranch.trace_contacts!). The continuous-time race gathers a case's
reachable contacts only when some intervention says `true`, so an
intervention that does not trace costs nothing. The default reads the methods
themselves: `true` for a type with a `trace_contacts!` method of its own, so an
intervention written outside the package need not declare it. A type with a
`trace_contacts!` method that should not count, such as one that only opts out
of tracing as [`CapacityConstrained`](@ref)'s does, defines
`traces_contacts(::T) = false` itself.
"""
traces_contacts(iv::AbstractIntervention) = _stored_traits(typeof(iv)).traces_contacts

"""
    traces_source(intervention) -> Bool

Whether `intervention` traces a case back to its own infector rather than
forward to the people it infected: the simulation then calls its
[`trace_contacts!`](@ref EpiBranch.trace_contacts!) a second time per case, as
documented there. Default: `false`, so writing `trace_contacts!` for forward
tracing (as [`ContactTracing`](@ref) does) never also triggers a backward
call; a backward-tracing intervention such as [`SourceTracing`](@ref) declares
`traces_source(::T) = true` itself. Unlike [`traces_contacts`](@ref
EpiBranch.traces_contacts), this is not inferred from the methods an
intervention defines, since both directions are written through the same
`trace_contacts!` verb.
"""
traces_source(::AbstractIntervention) = false

"""
    removes_source(intervention) -> Bool

For an intervention declaring [`traces_source`](@ref EpiBranch.traces_source):
whether its backward [`trace_contacts!`](@ref EpiBranch.trace_contacts!) can
remove the infector it is offered. If it can, the simulation then traces
forward from an infector that was not already isolated. It also traces forward
again from an infector whose isolation moved earlier, whatever this answers.
The default is `true`; a type that never removes the infector declares
`removes_source(::T) = false`.

[`SourceTracing`](@ref) asks its [`TraceAction`](@ref EpiBranch.TraceAction),
and a `TraceAction` answers `true` by default.
"""
removes_source(::AbstractIntervention) = true

"""
    keep_active(intervention, state, targets, is_new) -> iterable of Int

The ids of the `targets` a case reached that a ring of contact tracing grows
from. Default: none.

Every built-in model asks it during tracing, straight after
[`trace_contacts!`](@ref) for each case or ring member the ring grows from,
with the contacts that call received: return those the ring is traced onward
from. On a branching process their own contacts are then drawn, if they can be
before the person settles (see
[`reads_settled_state`](@ref EpiBranch.reads_settled_state)). It is not asked
when no intervention traces.

`is_new[i]` is always `false`; it is kept so that methods written against
the four-argument form still apply."""
keep_active(::AbstractIntervention, state, targets, is_new) = ()

"""Whether an intervention is in effect at this point of the simulation (for
example after a [`Scheduled`](@ref) start). Default: always."""
is_active(::AbstractIntervention, ::SimulationState) = true

"""
    Risk(event_time, block_probability, release_time)

How an intervention can prevent one infection: from `event_time` until
`release_time` (days), an infection that would happen is prevented with
probability `block_probability`. Every risk in force at the time of the
infection is drawn independently, and the contact is infected only if none of
them prevents it.

Each field is a number or a function `(rng, parent, contact, state) -> Real`,
for example vaccine efficacy that depends on age, or a quarantine's duration.
`parent` is the infector.

Leave `event_time = -Inf` (the default) for protection that does not start at
a particular time, such as reduced susceptibility. Leave `release_time = Inf`
(the default) for protection that never lapses, such as isolation or
quarantine with an infinite duration.

Returned by [`competing_risk`](@ref).
"""
struct Risk{T, P, R}
    event_time::T
    block_probability::P
    release_time::R
end
Risk(; event_time = -Inf, block_probability, release_time = Inf) =
    Risk(event_time, block_probability, release_time)
# The two-argument positional form a `competing_risk` method written before
# there was a release still builds a risk that never lapses.
Risk(event_time, block_probability) = Risk(event_time, block_probability, Inf)

"""
    competing_risk(intervention, parent, contact, state)
        -> Union{Nothing, Risk, collection of Risk}

How this intervention can prevent the infection of `contact` by `parent`
(the infector): one or more [`Risk`](@ref)s giving the probability and the
time window, or `nothing` if it has no effect on this infection. Default:
`nothing`.

An intervention that acts in more than one way, such as ring vaccination
reducing both the contact's susceptibility and the infector's onward
transmission, returns several risks, each applied independently: a tuple of
them, or any other collection that can be iterated and indexed, as the
built-in removals return a vector with one risk per stretch of removal.

A community introduction on a continuous-time model has no infector, and the
person being introduced stands in for one, so a risk that reads the infector
sees the contact itself. Return `nothing` when `parent === contact` if that is
not what your risk means, as a vaccination's onward-transmission risk does.

Risks are resolved after the infector's [`trace_contacts!`](@ref) and
[`intervention_actions`](@ref) have run, so a risk can read state that other
interventions have written on the contact (e.g. `:vaccination_time` set by
tracing-driven vaccination). Each infection is resolved at its own time, once
every earlier one has been.
"""
competing_risk(::AbstractIntervention, parent, contact, state) = nothing

"""
    intervention_time(intervention, individual)

Time (days) at which this intervention acts on a person, such as their
isolation time. [`Scheduled`](@ref) runs an intervention that defines this
whether or not its schedule is active at the case's or contact's own clock,
checks the schedule again at `intervention_time`, and undoes the effect with
[`reset!`](@ref EpiBranch.reset!) if that falls outside it.

Default: `-Inf`. An intervention relying on the default is instead gated
before it runs: with no named time, `reset!` has nothing to undo afterwards.
"""
intervention_time(::AbstractIntervention, ::Individual) = -Inf

"""
    infectious_removal_time(intervention, individual) -> Real

The time (days) at which this intervention ends `individual`'s infectious
period for good. Every built-in model, the [`BranchingProcess`](@ref) as much
as [`HomogeneousProcess`](@ref), [`MixingProcess`](@ref) and the network and
household models, ends each of a case's routes at the earliest such time
across the interventions [`risk_applies`](@ref EpiBranch.risk_applies) lets
reach it: `Isolation` at the isolation time (perfect isolation only,
`post_isolation_transmission = 0`) and `ContactTracing` at a quarantined
contact's trace time, when the isolation or quarantine has no end
(`duration = Inf`). The default `Inf`
(no removal) suits an intervention that reduces transmission per contact,
such as a leaky vaccine, which acts through
[`competing_risk`](@ref EpiBranch.competing_risk) instead. A model written
against [`generate_offspring`](@ref) or [`contacts_of`](@ref) reads it too.
"""
infectious_removal_time(::AbstractIntervention, ::Individual) = Inf

"""
    on_infection_settled!(intervention, individual, state, rng)

Continuous-time models only: called on each case as soon as its infection
time is fixed, before its onset, clinical course or other interventions are
worked out from it.

Use it for an effect that depends on when the person was actually infected.
For example, [`RingVaccination`](@ref) can vaccinate someone before they are
infected; whether post-exposure protection stops the infection is decided
here, once the infection time is known. Draw random numbers from the `rng`
passed in, not from `state`. Default: does nothing.
"""
on_infection_settled!(::AbstractIntervention, individual, state, rng) = nothing

"""
    on_late_trace!(intervention, individual, state)

Continuous-time models only: called for each contact a case offers to tracing
whose own infection is already settled, which happens when they were infected
before that case. It is also called for the infector a case is traced back to,
and for the case itself when that infector's contacts are then traced.
The trace may not have reached the person, and a later case can offer them
again: a method reads what tracing has recorded on the person.

`resolve_individual!` ran for the person before the trace. An intervention
that acts on what a trace records acts on it here. [`Isolation`](@ref) moves
the isolation of a person flagged with [`flag_for_isolation!`](@ref) to the
flagged time where that is earlier, or to the current time where the flagged
time is already past, in quarantine or not. A flag refused by
[`Scheduled`](@ref), [`CapacityConstrained`](@ref) or [`HeldCapacity`](@ref)
does not use up the person's later ones. A flag for a time the wrapper would
admit is proposed again, and a flag inside the refused span is not. A person
traced before their own `resolve_individual!` runs is not passed here. An
intervention that moves an effect here also defines
[`standing_effect`](@ref EpiBranch.standing_effect). Default: does nothing.
"""
on_late_trace!(::AbstractIntervention, individual, state) = nothing

"""
    standing_effect(intervention, individual)

The effect `intervention` has in force on `individual` that
[`on_late_trace!`](@ref) may move, as a value
[`reinstate_effect!`](@ref EpiBranch.reinstate_effect!) can put back, or
`nothing` when there is none. [`Scheduled`](@ref) and the capacity wrappers
read it before a late trace. When the schedule or the budget refuses the
moved effect they undo it with [`reset!`](@ref EpiBranch.reset!) and put this
one back, so that the trace does not cost the person what they had.

An intervention whose `on_late_trace!` moves an effect defines this and
`reinstate_effect!`. Without them these wrappers pass no late trace on for a
person whose effect already stands. Default: `nothing`.
"""
standing_effect(::AbstractIntervention, individual) = nothing

"""
    reinstate_effect!(intervention, individual, state, effect)

Put `effect` back on `individual`, as
[`standing_effect`](@ref EpiBranch.standing_effect) returned it. Called only
when no effect of `intervention` stands on the person. Default: does nothing.
"""
reinstate_effect!(::AbstractIntervention, individual, state, effect) = nothing

"""
    reset!(intervention, individual)

Undo this intervention's effect on a person. [`Scheduled`](@ref) calls it
when the effect would have happened before `start_time`. Default: does
nothing.
"""
reset!(::AbstractIntervention, ::Individual) = nothing

"""
    risk_applies(intervention, route) -> Bool

Whether this intervention's [`competing_risk`](@ref EpiBranch.competing_risk)
acts on infections through a given transmission route, and whether its
[`infectious_removal_time`](@ref EpiBranch.infectious_removal_time) can close
that route. `route` is a [`RouteWindow`](@ref), or `nothing` for an infection
from outside the population. A model with a single route names it
`:transmission`, as does each [`Infectiousness`](@ref) window of a
[`BranchingProcess`](@ref) that is not given its own `name`; the window lists
whatever states it has in `until`, and names no `from`. A model written against [`generate_offspring`](@ref) has one such
window, and one written against [`contacts_of`](@ref) a single `:transmission`
route. The default is `true`: protection
such as vaccination follows a person across routes. [`Scheduled`](@ref) and
[`CapacityConstrained`](@ref) answer for the intervention they contain, and so
does [`OnRoutes`](@ref), narrowed further to the routes it names.

[`Isolation`](@ref) and [`ContactTracing`](@ref) act on every route, and not on infections
from outside the population; wrap either in [`OnRoutes`](@ref) to isolate or
quarantine a case out of only some of a model's named routes, such as
community contact while a household it still lives in stays open. Other
interventions may select routes by any property of the route. This does not
affect protection set by the model itself.
"""
risk_applies(::AbstractIntervention, route) = true

"""
    prevents_contact(source) -> Bool

Whether an infection that this intervention blocks was never a contact at
all, as opposed to a contact that did not transmit. `source` is the
intervention, or any other risk source a model composes through
[`transmission_risks`](@ref EpiBranch.transmission_risks).

A measure that stops the infection while people still meet, such as a mask or
a partly effective vaccine, leaves the blocked contact in the outbreak: it is
listed by [`contacts`](@ref) and tracing can reach it. A measure that stops the
meeting itself, such as isolation in hospital or a closed school, has no
contact to list or trace, so the models drop the contact instead. Return
`true` for the second kind. The default is `false`, the cautious answer: the
contact is kept.

If several sources block the same contact, it is dropped when any source that
returns `true` blocks it, wherever that source sits in the stack. The
built-in [`Isolation`](@ref) and [`Quarantine`](@ref) take this as a keyword
(`prevents_contact`, default `true`). Isolation at home, where household
contacts continue, is `Isolation(...; prevents_contact = false)`.
[`Scheduled`](@ref), [`CapacityConstrained`](@ref) and [`OnRoutes`](@ref)
answer for the intervention they contain.
"""
prevents_contact(source) = false

# A removal's duration, drawn or given. A negative or `NaN` one puts the
# release before its own start, which would read as a permanent removal, so
# it is refused here. Zero is allowed and means no removal:
# `infectious_removal_time` reports nothing to close a window with.
function _removal_duration(duration, rng, individual, what)
    d = _sample_time(duration, rng, individual)
    (isnan(d) || d < 0) && throw(
        ArgumentError(
            "$what must not be negative, got $d for individual $(individual.id)"
        )
    )
    return d
end

# One risk per stretch a removal took the host out for, a release of `Inf`
# standing for a removal that never ends. A likelihood takes the same
# stretches out of each pair's exposure, which is what keeps the two in step.
function _removal_risks(
        parent::Individual{T}, block_probability, key = REMOVAL_STRETCHES_KEY
    ) where {T}
    stretches = get(parent.state, key, nothing)
    # Recorded in the host's own number type, as `record_removal!` does, the
    # stretches are walked without dispatching on each; anything else is
    # walked as `Any`.
    if stretches isa Vector{Tuple{T, T}}
        return isempty(stretches) ? nothing : _StretchRisks(stretches, block_probability)
    end
    (stretches === nothing || isempty(stretches)) && return nothing
    return _StretchRisks(collect(Any, stretches)::Vector{Any}, block_probability)
end

# The risks of `_removal_risks`, a vector of them made one at a time as they
# are read rather than gathered first.
struct _StretchRisks{R, V, P} <: AbstractVector{R}
    stretches::V
    block_probability::P
end
function _StretchRisks(stretches::Vector{Tuple{T, T}}, p::P) where {T, P}
    return _StretchRisks{Risk{T, P, T}, typeof(stretches), P}(stretches, p)
end
_StretchRisks(stretches::Vector{Any}, p::P) where {P} =
    _StretchRisks{Risk, Vector{Any}, P}(stretches, p)
Base.size(r::_StretchRisks) = size(r.stretches)
Base.@propagate_inbounds function Base.getindex(r::_StretchRisks, i::Int)
    a, b = r.stretches[i]
    return Risk(event_time = a, block_probability = r.block_probability, release_time = b)
end

"""
    analytic_offspring_effect(intervention, offspring) -> offspring or nothing
    analytic_offspring_effect(intervention, offspring, spec) -> offspring or nothing

Return the offspring distribution a case draws from under `intervention`, given
the one a bare process would use (a `Distribution` for a single-type process, a
[`MultiTypeOffspring`](@ref) for a multi-type one). Define a method only when
the effect is exact in closed form on its own, and return a law the analytical
functions take: a `Poisson`, a `NegativeBinomial`, or a
[`GeneratingFunctionOffspring`](@ref) built from the offspring's generating
function or probability mass function. A population-level reduction of R by a
factor `p`, for example, turns `NegBin(R, k)` into `NegBin(p * R, k)`, as
[`MassVaccination`](@ref)'s method does for a campaign already complete
before the simulation starts.

The three-argument form also receives the [`ModelSpec`](@ref) (or process that
stores its own interventions), for an effect that needs more than the
offspring law itself, such as the generation-time distribution or the
incubation period. Its default falls back to the two-argument method, so an
intervention whose effect does not depend on the rest of the model need only
define that one; [`Isolation`](@ref) defines the three-argument form, since its
effect on R depends on how its timing overlaps the generation time.

Return `nothing` where the effect has a closed form for some settings or
offspring distributions but not for these. [`chain_size_distribution`](@ref) and
the chain-size and chain-length likelihoods then simulate, and the functions
listed below throw. An error thrown by the method reaches the user.

An effect with no closed form at all, such as contact tracing's or ring and
group vaccination's, has no method of either arity. The generic method throws
an error, which makes [`extinction_probability`](@ref),
[`epidemic_probability`](@ref), [`probability_contain`](@ref),
[`reproduction_number`](@ref), [`proportion_transmission`](@ref),
[`proportion_cases_individual`](@ref), [`proportion_cases_offspring`](@ref),
[`proportion_cluster_size`](@ref), `end_of_outbreak_probability` and
[`offspring_distribution`](@ref) throw too when called on a [`ModelSpec`](@ref),
or a process that stores its own interventions, holding an intervention that
has no method.
"""
function analytic_offspring_effect(iv::AbstractIntervention, offspring)
    return _refuse_effect(iv, "no `analytic_offspring_effect` method")
end

function _refuse_effect(iv, why)
    return _refuse(
        "$(typeof(iv)) has no closed-form effect on the offspring distribution " *
            "($why), so this analytical function " *
            "cannot account for it. Compute the quantity from simulated outbreaks, " *
            "simulate(spec, n), instead. For containment, " *
            "containment_probability(spec, n) gives the simulated answer " *
            "and probability_contain(R, k; ind_control, pop_control) an approximation."
    )
end

function analytic_offspring_effect(iv::AbstractIntervention, offspring, spec)
    return analytic_offspring_effect(iv, offspring)
end

"""
    analytic_asymptomatic_share(intervention) -> Real or nothing

The share of cases that `intervention` makes asymptomatic, on top of
`prob_asymptomatic`, in the closed form of [`Isolation`](@ref). A case with no
onset time never self-reports, so this share lowers the isolated fraction.
Define a method for an intervention that removes onsets (a vaccine with a
`disease_efficacy = (symptomatic = ...)`, say) if its share of cases, not of the population, is exact
in closed form. Return `nothing` for settings where it is not: the likelihoods then
simulate, and the functions with only an analytical answer throw. An error thrown by
the method reaches the user.

The default returns `0.0` for an intervention that leaves symptoms alone. It
throws an `ArgumentError` for one that [`removes_onsets`](@ref EpiBranch.removes_onsets),
including one inside a wrapper such as [`Scheduled`](@ref). A wrapper stays
refused unless it defines its own method. [`MassVaccination`](@ref) defines one
for a campaign already complete before the simulation starts.
"""
function analytic_asymptomatic_share(iv::AbstractIntervention)
    for w in _wrapped_interventions(iv)
        removes_onsets(w) && _refuse(
            "$(typeof(w)) removes symptom onsets but has no " *
                "`analytic_asymptomatic_share` method, so Isolation's analytic " *
                "effect cannot account for it; simulate instead."
        )
    end
    return 0.0
end

"""
    removes_onsets(intervention) -> Bool

Whether `intervention` can leave a case with no symptom onset, as a vaccine does
through a non-zero `symptomatic` entry of its `disease_efficacy`. Default: `false`.
The closed form of [`Isolation`](@ref) refuses an intervention that answers
`true` unless it defines [`analytic_asymptomatic_share`](@ref
EpiBranch.analytic_asymptomatic_share).
"""
removes_onsets(::AbstractIntervention) = false

"""
    has_effect(intervention) -> Bool

Whether `intervention` can change a simulation or a likelihood. [`ModelSpec`](@ref)
asks this of each intervention it is given and warns when one answers `false`,
so an inert intervention does not run unnoticed.

The default reads the method tables: `true` for a type with a method of its own,
at an arity the simulation calls, for one of the package's
intervention hooks. An intervention that reaches the model
some other way, through a seam a package of its own defines for instance,
defines `EpiBranch.has_effect(::MyIntervention) = true` to say so. The question
is asked once per intervention type, so the answer should not depend on the
instance.
"""
function has_effect(iv::AbstractIntervention)
    T = typeof(iv)
    return any(_effect_hooks()) do (f, n, _)
        _has_own_method(f, T, AbstractIntervention, n)
    end
end

# The traits `time_aware`, `resolves_under_capacity`, `discovers_actions`,
# `traces_contacts` and `has_competing_risk` are answered from the methods a
# type defines. The method tables are read once per type, when a `ModelSpec` is
# built (`_store_traits!`). The answer is stored here and a run reads it from
# here. A trait method written for a type is more specific than the defaults
# below and overrides the inferred answer.
struct _InferredTraits
    time_aware::Bool
    resolves_under_capacity::Bool
    discovers_actions::Bool
    traces_contacts::Bool
    has_competing_risk::Bool
    world::UInt
end

# Replaced whole on every update, never mutated, so a run can read it without
# the lock.
const _STORED_TRAITS = Ref(Dict{Type, _InferredTraits}())
const _STORED_TRAITS_LOCK = ReentrantLock()

function _infer_traits(T::Type)
    # The inherited forwarding methods of a wrapper are not the hooks of the
    # type itself, so a wrapper is compared against `InterventionWrapper`; an
    # action is compared against `TraceAction`, which has the same fallbacks.
    base = T <: TraceAction ? TraceAction :
        T <: InterventionWrapper ? InterventionWrapper : AbstractIntervention
    own(hooks) = all(h -> _has_own_method(h, T, base), hooks)
    return _InferredTraits(
        own((intervention_time,)),
        own((capacity_key, resolve_individual!)),
        own((intervention_actions,)),
        own((trace_contacts!,)),
        own((competing_risk,)),
        Base.get_world_counter()
    )
end

# Infers the traits of `T` unless they were inferred in the current state of
# the method tables. A method defined later, from an editor reload or a hook
# rewritten in the REPL, advances the world counter. The next `ModelSpec` then
# infers again.
function _store_traits!(T::Type)
    t = get(_STORED_TRAITS[], T, nothing)
    t !== nothing && t.world == Base.get_world_counter() && return t
    t = _infer_traits(T)
    lock(_STORED_TRAITS_LOCK) do
        d = copy(_STORED_TRAITS[])
        d[T] = t
        _STORED_TRAITS[] = d
    end
    return t
end

function _stored_traits(T::Type)
    t = get(_STORED_TRAITS[], T, nothing)
    return t !== nothing && t.world == Base.get_world_counter() ? t : _store_traits!(T)
end

"""
    trait_components(intervention) -> Tuple

The parts of `intervention` whose methods answer the inferred traits for it,
such as the action a tracer holds. [`ModelSpec`](@ref) reads their traits as
well. Default: `()`. A wrapper returns the intervention it wraps.
"""
trait_components(::AbstractIntervention) = ()

_store_traits!(component) = _store_traits!(typeof(component))
function _store_traits!(iv::AbstractIntervention)
    _store_traits!(typeof(iv))
    foreach(_store_traits!, trait_components(iv))
    return nothing
end

"""
    time_aware(intervention) -> Bool

Whether `intervention` has its own [`intervention_time`](@ref
EpiBranch.intervention_time), which by the contract of that hook comes with a
[`reset!`](@ref EpiBranch.reset!) that undoes whatever it names. If `true`,
[`Scheduled`](@ref) runs the intervention unconditionally and afterwards undoes
whatever falls outside the schedule. If `false`, it gates the intervention up
front.

The answer is inferred from the methods the type defines, and an intervention
needs no declaration. Define `EpiBranch.time_aware(::MyIntervention)` to
override the inferred answer. A wrapper without a method of its own asks the
intervention it wraps.
"""
time_aware(iv::AbstractIntervention) = _stored_traits(typeof(iv)).time_aware

"""
    resolves_under_capacity(intervention) -> Bool

Whether `intervention` writes its effect directly in
[`resolve_individual!`](@ref EpiBranch.resolve_individual!), or proposes it as
an [`InterventionAction`](@ref EpiBranch.InterventionAction), as a dose and
[`Isolation`](@ref) do. [`CapacityConstrained`](@ref) and
[`HeldCapacity`](@ref) ration the first kind by calling
[`reset!`](@ref EpiBranch.reset!) to undo the effect for anyone the budget turns
away. They ration the second kind through the action funnel.

The answer is inferred from the methods the type defines: `true` for one with
methods of its own for both [`capacity_key`](@ref EpiBranch.capacity_key) and
`resolve_individual!`. Define `EpiBranch.resolves_under_capacity(::MyIntervention)`
to override it, for an intervention that proposes its effect as an action
despite having both. A wrapper without a method of its own asks the
intervention it wraps.
"""
resolves_under_capacity(iv::AbstractIntervention) =
    _stored_traits(typeof(iv)).resolves_under_capacity

"""
    discovers_actions(intervention) -> Bool

Whether `intervention` finds actions of its own to propose. The race offers it
candidates per settled case. An intervention answering `false` is never offered
candidates and adds no per-case cost.

The answer is inferred from the methods the type defines: `true` for one with an
[`intervention_actions`](@ref EpiBranch.intervention_actions) method of its own.
Define `EpiBranch.discovers_actions(::MyIntervention)` to override it, for a
method that proposes nothing in some settings. A wrapper without a method of its
own asks the intervention it wraps. [`ContactTracing`](@ref) asks its action,
because it always forwards.
"""
discovers_actions(iv::AbstractIntervention) = _stored_traits(typeof(iv)).discovers_actions

"""
    proposes_actions(intervention) -> Bool

Whether the simulation offers `intervention` candidates per settled case. This
holds when [`discovers_actions`](@ref) does and the intervention is not offered
the whole population at once ([`acts_on_population`](@ref
EpiBranch.acts_on_population)). [`CapacityConstrained`](@ref) and
[`HeldCapacity`](@ref) are asked for actions even when the intervention they wrap
proposes none, so wrapping one with nothing to ration fails when the run starts.
They answer `false` for an intervention that rations through
[`resolves_under_capacity`](@ref) instead.
"""
function proposes_actions(iv::AbstractIntervention)
    acts_on_population(iv) && return false
    return discovers_actions(iv)
end

"""
    has_competing_risk(intervention) -> Bool

Whether `intervention` can supply a [`competing_risk`](@ref
EpiBranch.competing_risk). When some intervention answers `true`, the
continuous-time race keeps every proposal to a contact instead of only the
earliest, because a blocked contact must then fall back to a later one. An
intervention answering `false` adds no cost to a run without other risks.

The answer is inferred from the methods the type defines: `true` for a type with
a `competing_risk` method of its own. Every wrapper forwards the hook and
answers `true`. Define `EpiBranch.has_competing_risk(::MyIntervention)` to
override it, for a risk that comes through some other route.
"""
has_competing_risk(iv::AbstractIntervention) = _stored_traits(typeof(iv)).has_competing_risk
