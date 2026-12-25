# Intervention hooks

This page lists every hook an intervention can define, when the simulation calls it, and its arguments and return value. The [guide to writing an intervention](writing-interventions.md) starts from a worked example and the five hooks most interventions need. A hook an `AbstractIntervention` does not define leaves the simulation unchanged.

## Order of steps

Every built-in model settles one case at a time, in order of infection time, and a model written against `generate_offspring` or `contacts_of` (see [New transmission structures](new-structures.md)) does the same. The index cases are settled first. For each case:

```text
case's infection time fixed
  1. on_infection_settled!
  2. clinical transitions, then resolve_individual!
  3. trace_contacts!             (ring members: also keep_active)
  4. intervention_actions        (admitted by Scheduled and CapacityConstrained)
  5. potential infections of the case join the queue, ordered by infection time
        for each, when the simulation reaches it:
        competing_risk of every intervention, and the built-in risks
        -> the contact is infected only if no risk blocks it
```

A branching process draws the case's contacts, each with a potential infection time, at step 3. A contact becomes an `Individual` when its infection is decided, or earlier when tracing or the actions of an intervention reach it, and `initialise_individual!` runs then.

From step 2 on, `state.max_infection_time` is the case's infection time and `state.cumulative_cases` counts the case and those settled before it. A [`Scheduled`](@ref) condition reads these for `start_after_cases`; `start_time` and `end_time` are checked against `isolation_time` or `intervention_time` instead.

Interventions apply in the order of `interventions = [...]`, and each sees what earlier ones wrote for the same case. Every intervention's `trace_contacts!` for a case runs before any intervention's `intervention_actions` for it.

A [`Risk`](@ref) is what `competing_risk` returns. `Risk(event_time = t, block_probability = p)` blocks a transmission at or after `t` with probability `p`, and an optional `release_time` ends the block, as for a quarantine. Return `nothing` for an unaffected pair, or a tuple of risks when it acts in more than one way, as a vaccination does on the contact and on the infector. A measure that changes *how many* people a case infects belongs in the offspring distribution instead (see [Change how many people each case infects](@ref)).

## All hooks

The first five rows are the ones most interventions need.

| Hook | Called | Receives and returns |
|---|---|---|
| `initialise_individual!(iv, individual, state)` | Once, when each person is created | The `Individual`, whose `state` holds `:infected = false` and the values the model and population characteristics set (use `get!` for a key that may be set). Sets values in `individual.state`. |
| `resolve_individual!(iv, individual, state)` | Once per infected case, after its clinical transitions and before it infects anyone | The case, with `state.max_infection_time` at its infection time. Sets values in `individual.state`. |
| `trace_contacts!(iv, state, infector, contacts[, not_before])` | Once per case, before any of its contacts is known to be infected; also once per ring member, and again with the case's own infector for an intervention with `traces_source` set to `true` | The case and the contacts it reached that it can still affect, and from some models when each became a contact (the four-argument method is used when the model gives no times). On the backward call `contacts` is `(source,)`. Sets values on the contacts. |
| `intervention_actions(iv, state, candidates)` | Once per case, after every intervention's `trace_contacts!` | The people [`EpiBranch.action_candidates`](@ref) chooses. Returns `nothing` or a vector of [`EpiBranch.InterventionAction`](@ref)s for the schedule and capacity limits to admit (see [Intervention actions](@ref)). |
| `competing_risk(iv, parent, contact, state)` | Per infector–contact pair, when the simulation reaches each potential infection | The infector and one contact. Returns `nothing`, one [`Risk`](@ref) or a collection of them. |
| `initialise_episode!(iv, individual, state)` | On a reinfected person, as the new episode is settled, before `resolve_individual!`; never at creation | The reinfected `Individual`, whose `state` still holds what stands on them, such as a quarantine. Refreshes values that belong to one episode, such as a test result. |
| `keep_active(iv, state, targets, is_new)` | During tracing, straight after `trace_contacts!` | The contacts `trace_contacts!` received, and an `is_new` flag for each, always `false`. Returns the ids of the contacts the ring is traced onward from (default: none). |
| `on_infection_settled!(iv, individual, state, rng)` | Every built-in model, once a case's infection time is fixed, before its onset or clinical transitions read it | The case and the random number generator. Sets values on the case. |
| `infectious_removal_time(iv, individual)` | Every built-in model, when a case's infectious period is closed | A person. Returns the time this intervention removes them from onward transmission (default `Inf`). |
| `action_candidates(iv, state, current, traced, is_pending, members, contacts)` | Once per case, to choose the candidates for `intervention_actions` | The settled case, the people tracing reached from it (or `nothing`), `is_pending(id)`, the ids of everyone in the run and the model's contacts. Returns a vector of candidates: by default the case and the contacts it can still reach. [`GroupVaccination`](@ref) offers the members of the case's group. Iterating over `members` costs time proportional to the size of the run for each case. |
| `traces_contacts(iv)` | When a model decides whether to collect a case's contacts at all | `true` if this intervention traces. Default `true` for a type with a `trace_contacts!` method of its own. |
| `traces_source(iv)` | When the simulation decides whether to make the backward `trace_contacts!` call | `true` if this intervention traces a case back to its infector. Default `false`; [`SourceTracing`](@ref) declares it. |
| `removes_source(iv)` | After the backward call, when the simulation decides whether to trace forward again from the infector | Whether the backward call can remove the infector. Default `true`; [`SourceTracing`](@ref) asks its action, and `removes_source(::MyAction) = false` says an action of your own removes nobody, as `FlagOnly` and `RecordOnly` do. A wrapper asks the intervention it wraps. |
| `acts_on_population(iv)` | Once before any case is processed, and for each contact a branching process creates | Whether the actions belong to the whole population, so `intervention_actions` is called once with every member. Default `false`; [`MassVaccination`](@ref) declares it. |

### Traits rarely needed

These are traits with defaults. Most interventions never define them, and where a default is inferred from the methods you wrote, you define the trait only to override the inference. A wrapper asks the intervention it wraps.

| Trait | Used for | Default |
|---|---|---|
| `gates_on_population_clock(iv)` | Whether the effect depends on the population's clock or case count, as for [`Scheduled`](@ref), [`CapacityConstrained`](@ref) and [`HeldCapacity`](@ref). A model with no such clock refuses an intervention that answers `true`. | `true`; declare `false` for a type that uses neither |
| `offers_when_due(iv)` | Whether each population-wide action is offered on its own date, to those still susceptible then, rather than admitted before the race starts. A wrapper that rations a budget defines it `true`; [`CapacityConstrained`](@ref) answers `true` for a finite budget. | `false` |
| `needs_contacts(iv)` | Whether candidates come from the model's named contacts, so the intervention can be offered actions on a model that names none. | `true`; [`GroupVaccination`](@ref) declares `false` |
| `has_effect(iv)` | Whether the intervention can change a simulation or a likelihood; `ModelSpec` warns on `false`. | `true` for a type with a method of its own, with the right number of arguments, for a hook it can act through |
| `time_aware(iv)` | Whether `Scheduled` runs the intervention and undoes what falls outside its window with `reset!`, rather than gating it up front. | `true` for a type with an `intervention_time` method of its own |
| `resolves_under_capacity(iv)` | Whether the intervention writes its effect in `resolve_individual!` (rationed by `reset!`) rather than proposing it as an action. | `true` for a type with its own `capacity_key` and `resolve_individual!` methods |
| `discovers_actions(iv)`, `proposes_actions(iv)` | Whether the intervention finds actions of its own, and whether it is offered candidates per settled case (`false` for `acts_on_population`). | `discovers_actions` is `true` for a type with its own `intervention_actions` method |
| `has_competing_risk(iv)` | Whether the intervention can supply a `competing_risk`, so the race keeps fallback proposals for a blocked contact. | `true` for a type with its own `competing_risk` method, which includes every wrapper |
| `risk_applies(iv, route)` | Whether the intervention's risk applies on a route (`RouteWindow`, or `nothing` for an introduction from outside). | `true` |
| `standing_block(iv)` | Whether a certain block ends a pair's contacts for good on a fixed-population model. | `false` |
| `may_lapse(iv)` | Whether the intervention can lift a block, as a seasonal closure does. | `false`; `Scheduled` returns `true` and the other wrappers forward it |
| `prevents_contact(iv)` | Whether a contact the intervention blocks never happened, so is left out of [`contacts`](@ref) and out of the reach of tracing. | `false`; [`Isolation`](@ref) and [`Quarantine`](@ref) default to `true` and take it as a keyword |
| `analytic_offspring_effect(iv, offspring[, spec])` | The offspring distribution a case has under the intervention, or `nothing` if it has no closed form for these settings, for an analytical function such as [`extinction_probability`](@ref) called on a `ModelSpec` holding it. | No method, or `nothing`: the function stops with an error |
| `analytic_asymptomatic_share(iv)` | The share of cases the intervention makes asymptomatic, on top of `prob_asymptomatic`, or `nothing` if it has no closed form for these settings, when the closed form of [`Isolation`](@ref) is used. | `0.0`; an intervention for which `removes_onsets` is `true` is refused. [`MassVaccination`](@ref) defines it |
| `removes_onsets(iv)` | The closed form of [`Isolation`](@ref) is used on a `ModelSpec` holding the intervention. | Whether the intervention can leave a case with no symptom onset. Default `false`; a vaccine with a non-zero `symptomatic` entry in `disease_efficacy` answers `true`. |
| `required_transitions(iv)` | Once per intervention, when a `ModelSpec` is built. | A tuple of the transitions the `progression` must hold: types such as `Testing`, or pairs such as `Testing => :pcr`. Default `()`. |
| `trait_components(iv)` | Once per intervention, when a `ModelSpec` is built. | A tuple of the parts whose own hooks answer the inferred traits (`traces_contacts` and the others). Default `()`; a wrapper returns what it wraps and `ContactTracing` and `SourceTracing` their action. |

`analytic_offspring_effect` is for the rare intervention with an exact closed-form effect on the offspring distribution. One that cuts the R of every case by a fixed proportion `p` turns `NegBin(R, k)` into `NegBin((1 - p) * R, k)`, which its method returns. [`MassVaccination`](@ref) has such a method for a campaign complete before the simulation starts, and `Isolation` defines the three-argument form. Contact tracing, ring vaccination and group vaccination have none, nor has the border closure from [Extending EpiBranch](@ref "A custom intervention: closing a border").

An effect can be exact for some settings only; return `nothing` for the others:

```julia
struct PartialClosure <: EpiBranch.AbstractIntervention
    start_time::Float64
    reduction::Float64
end

function EpiBranch.competing_risk(iv::PartialClosure, parent, contact, state)
    return Risk(event_time = iv.start_time, block_probability = iv.reduction)
end

function EpiBranch.analytic_offspring_effect(iv::PartialClosure, offspring)
    iv.start_time <= 0 || return nothing
    return scale_distribution(offspring, 1 - iv.reduction)
end
```

[`chain_size_distribution`](@ref) and the chain-size and chain-length likelihoods then simulate, using `competing_risk`. [`extinction_probability`](@ref) and the other analytical functions stop with an error naming the intervention.

The [`AbstractIntervention`](@ref) docstring and the [Extension reference](@ref "Continuous-time models: further details") have the remaining details for the continuous-time models.

## Hooks by model

Every model, built in or written against `generate_offspring` or `contacts_of`, decides each potential infection in order of infection time and calls every hook. Forward contact tracing needs a model that can name the contacts of each case, and every built-in model can.

- **Removals work everywhere.** An intervention that removes a case from transmission (isolation, quarantine once traced, hospitalisation) shortens the infectious period, which every model has. [`SourceTracing`](@ref) is a removal too: a case's infector is read off the transmission tree, and on a branching process the infector's contacts not yet infected are blocked once it is quarantined.
- **Blocks on a contact work everywhere.** A leaky vaccine, partially effective prophylaxis and per-person susceptibility and infectiousness are put to the risks when the simulation reaches each potential infection. On a fixed-population model a blocked contact does not transmit and the pair keeps meeting, so the pair's next contact is drawn later. On a branching process, or for an exposure named through `contacts_of`, the blocked contact is lost.
- **Likelihoods refuse what they cannot represent.** On a network or household model, `loglikelihood(data, spec)` refuses a per-contact block that does not come from a recorded removal stretch (`RingVaccination`'s `post_exposure_efficacy`, say), or an effect not declared through `infection_likelihood_compatible`, `susceptibility_components` or `infectiousness_scaling`. Complete and leaky isolation are fitted exactly, and so is vaccination within the limits in [Likelihood compatibility](@ref), when the fit is given the same `spec` as the simulation. Fitting with a `spec` that leaves the intervention out gives no error but disagrees with the simulation.
- **Actions need no future knowledge.** An intervention with an `intervention_actions` method is offered the case and the contacts it can still reach. One that chooses its own candidates writes an `EpiBranch.action_candidates` method. Its actions must work without the infection time of a contact not yet infected and must not change a case already settled. The narrowing needs a model that can name contacts, unless the intervention declares `EpiBranch.needs_contacts(iv) = false`, as group vaccination does.
- **A branching process also offers each new contact.** Each contact is offered alone as it is created, so a group's dose reaches a member who joins later. Those actions are admitted at any finite time, even one before the clock. Ring vaccination admits a dose for a contact not yet exposed as though any `eligibility_window` were open, and withdraws it through `EpiBranch.on_infection_settled!` once the contact's own infection settles and the window turns out not to cover it.
- **Population-wide actions are offered once.** With `EpiBranch.acts_on_population(iv) = true`, the actions are offered once, before any case settles, to every member and to each contact a branching process creates. [`MassVaccination`](@ref) declares it.
- **Contact tracing needs the contacts.** Its action is a removal and applies on every model, but it has to know who a case's contacts were. A fixed-population model reports `EpiBranch.supplies_contacts(model) = true` and passes a `contacts` function that returns contact ids, or `(id, time)` pairs when some contacts arise only after the case's infection, such as at a funeral (`contacts_from = :died` on a `RoutedNetwork` route). `ContactTracing` starts the trace delay of a contact no earlier than `time`.

### Order of steps on the two kinds of model

On both kinds of model a contact is traced when its *infector* is settled, before the contact's own clinical transitions and `resolve_individual!` run. An intervention must not assume nothing is yet written onto a contact, or that the contact's own values are set. On the fixed-population models the contact's infection time and onset are not yet known either, so `Isolation` treats a quarantine in place as a competing route to isolation and keeps the earlier time. Once a case is settled its infectious period and onward transmissions are fixed, so tracing reaches only contacts whose own infection is not yet settled.

An intervention can rely on the following:

- `resolve_individual!` runs on a case before it infects anyone, so a risk can read what it wrote on the infector.
- A case's `trace_contacts!`, `intervention_actions` and `keep_active` run before any of its contacts is known to be infected, so a risk can read what they wrote on the contact (for example `:vaccination_time`).
- `keep_active` runs before its contacts are known to be infected, so choose by what tracing wrote, as `ContactTracing` does, not by `:infected`. A contact it keeps that is then infected goes on as a case anyway.

## The hooks in the built-in interventions

These simplified versions of the source show one hook each. They call internal functions and do not run alone.

`initialise_individual!`: `ContactTracing` sets the two values it keeps on every new person.

```julia
function initialise_individual!(::ContactTracing, individual, state)
    individual.state[:traced] = false
    individual.state[:quarantined] = false
    return nothing
end
```

`resolve_individual!`: `Isolation` works out when the case is isolated, from its onset time plus a sampled delay or an earlier time from contact tracing, then draws how long the isolation lasts and passes the end to `set_isolated!` as `release_time`.

```julia
function resolve_individual!(iso::Isolation, individual, state)
    onset = onset_time(individual)
    test_time = if is_test_positive(individual)
        onset + sample_value(iso.delay, state.rng, individual)
    else
        Inf
    end
    traced_time = max(EpiBranch.traced_isolation_time(individual), onset)
    start = min(test_time, traced_time)
    isfinite(start) || return nothing
    duration = _removal_duration(
        iso.duration, state.rng, individual, "`Isolation`'s `duration`"
    )
    set_isolated!(individual, start; release_time = start + duration)
    return nothing
end
```

`trace_contacts!`: `ContactTracing` goes through the contacts a case reached and applies its trace action (`Quarantine`, `FlagOnly` or `RecordOnly`) to each that is eligible and reached. The trace is timed from [`trigger_time`](@ref EpiBranch.trigger_time). Leaving out the depth of the ring and the contacts' `not_before` times, it reads:

```julia
function trace_contacts!(ct::ContactTracing, state, infector, contacts)
    rng = state.rng
    for ind in contacts
        is_eligible(ct.eligibility, infector, ind, state) || continue
        iszero(traces(ct.trace_rate, infector, ind, state, rng)) && continue
        trace_delay = sample_value(ct.delay, rng, infector)
        trace_time = trigger_time(ct.eligibility, infector, ind, state) + trace_delay
        apply_trace!(ct.action, ind, state, trace_time, rng)
        record_capacity_use!(ct.action, ind, state)
    end
    return nothing
end
```

A tracing rule is a subtype of `TraceRate` with a method of [`traces`](@ref EpiBranch.traces) that returns zero for a contact not traced and nonzero for one that is; a `Bool` still works.

A tracer of another shape works with the built-in ones through three functions:

- To have a [`CapacityConstrained`](@ref) or [`HeldCapacity`](@ref) ration what it does, collect the follow-up actions in a vector of [`EpiBranch.InterventionAction`](@ref) and end `trace_contacts!` with [`EpiBranch.admit_trace_actions!`](@ref)`(tracer, state, actions)`.
- A ring of contact tracing that passes through an already-infected neighbour calls every intervention's `trace_contacts!` from that neighbour, where [`EpiBranch.is_ring_hop`](@ref)`(infector)` is `true`. A tracer that starts a trace from each eligible case reads it to trace from the neighbour as a ring member only.
- To have [`Isolation`](@ref) isolate a traced contact when symptoms begin, as `FlagOnly` does, call [`EpiBranch.flag_for_isolation!`](@ref)`(contact, time)`.

`competing_risk`: see [A custom intervention: closing a border](@ref).
