# Writing an intervention

This page is for a control measure the package does not include: a treatment
that ends infections early, a vaccination campaign aimed at a particular group,
a rule for whose contacts are traced, a policy that starts on a given date or
is limited by the doses available. It also covers clinical events of your own,
such as testing, treatment or loss to follow-up, which use the same hooks. It
builds on the border closure in [Extending EpiBranch](extending.md), which used
a single method; here are all the steps of a simulation an intervention can act
at, and what each is for. The [words used in these pages](@ref "Words used in
these pages") are defined in that guide.

An intervention is a `struct` that subtypes `AbstractIntervention`. You write
methods only for the hooks it needs; every other hook leaves the simulation
unchanged.

## Handling of each case

Every built-in model, the branching process as much as the network,
household, homogeneous and mixing models, settles one case at a time, in
order of infection time. Once a case's infection time is fixed,
`on_infection_settled!` runs, then its clinical transitions and every
intervention's `resolve_individual!`. This is where `Isolation` works out when
a case is isolated, from its onset time.

A branching process then draws the case's contacts, each with a potential
infection time. A contact becomes an `Individual` when its infection is
decided, or earlier when tracing or an intervention's actions reach it.
`initialise_individual!` then sets the values the intervention keeps for it
(`ContactTracing` sets `:traced` to `false`). The network, household,
homogeneous and mixing models (the fixed-population models) create everyone at
the start.

On a model that can name a case's contacts (every built-in model), `trace_contacts!` acts on
the case's contacts not yet infected. Contact tracing happens here, and
`keep_active` chooses which traced contacts a ring grows from. Every
intervention with an `intervention_actions` method is then offered the case and
those contacts, and proposes actions on them, such as doses of a vaccine, which
go ahead only if their schedule and capacity limits allow. The case's potential
infections are then decided in order of infection time across the whole
outbreak, and `competing_risk` is asked about each when the simulation reaches
it, with the state as it stands then: a dose or quarantine recorded on the
contact since the infection time was drawn is in force. The contact is infected
only if nothing blocks it.

The index cases are settled in the same way first.

A model written against `generate_offspring` or `contacts_of` (see [New
transmission structures](new-structures.md)) is simulated the same way.

While a case's clinical transitions and intervention hooks run, from
`resolve_individual!` on, `state.max_infection_time` is that case's infection
time and `state.cumulative_cases` counts the case and those settled before it.
`on_infection_settled!` runs before that, and still sees the previous case's
values. A [`Scheduled`](@ref) condition reads these: `cumulative_cases` for a
`start_after_cases` count. `start_time`/`end_time` are checked differently,
against `isolation_time`/`intervention_time` rather than this clock; see
below.

Interventions are applied in the order they appear in `interventions = [...]`,
and each sees what earlier ones wrote for the same case.

A [`Risk`](@ref) is what `competing_risk` returns.
`Risk(event_time = t, block_probability = p)` blocks a transmission happening
at or after time `t` with probability `p`. An optional `release_time` ends the
block, for a removal such as quarantine that ends. Return `nothing` when the
intervention does not affect a pair, or a tuple of risks when it acts in more
than one way: a vaccination returns a risk on the contact (lower
susceptibility) alongside one on the infector (lower onward infectiousness).
A contact is infected only if no risk blocks it.

A measure that changes *how many* people a case infects, such as a cap on
gathering size, belongs in the offspring distribution instead; see [Change how
many people each case infects](@ref).

## All hooks

| Hook | Called | Receives | Returns |
|---|---|---|---|
| `initialise_individual!(iv, individual, state)` | Once, when each person is created | An `Individual` whose `state` holds `:infected = false`, the values its population characteristics set and any the model sets, such as `:type` or `:household`; use `get!` for a key that may already be set | `nothing`; sets values in `individual.state` |
| `initialise_episode!(iv, individual, state)` | On a reinfected person, as the new episode is settled and before `resolve_individual!`; never at creation | The reinfected `Individual`, whose `state` still holds what stands on them, such as a quarantine | `nothing`; refreshes values that belong to one episode, such as a test result; default does nothing |
| `resolve_individual!(iv, individual, state)` | Once per case, when it is settled: after its clinical transitions, before it infects anyone. Never for a person who is not infected | The case, with `state.max_infection_time` at its infection time | `nothing`; sets values in `individual.state` |
| `trace_contacts!(iv, state, infector, contacts[, not_before])` | Once per case, after it is settled and before any of its contacts is known to be infected or not; also once per ring member a ring of contact tracing grows from; a second time per case, for an intervention declaring `traces_source`, with the case's own infector | The case, the contacts it reached that it can still affect, and, from a model whose contacts can arise after the case's infection, when each became a contact (the four-argument method is called when the model gives no times, and by default for interventions that ignore them); on the second, backward call, `contacts` is the single-element `(source,)` | `nothing`; sets values on the contacts |
| `intervention_actions(iv, state, candidates)` | Once per case, after every intervention's `trace_contacts!` for it | The people [`EpiBranch.action_candidates`](@ref) chooses: by default the case and the contacts it can still reach (those tracing reached from it, where there was tracing). [`GroupVaccination`](@ref) is offered the members of the case's group | `nothing`, or a vector of [`EpiBranch.InterventionAction`](@ref)s to put through the schedule and capacity limits (see [Intervention actions](@ref)) |
| `keep_active(iv, state, targets, is_new)` | During tracing, straight after `trace_contacts!` | The contacts `trace_contacts!` received, and an `is_new` flag for each, always `false` | The ids of the contacts the ring is traced onward from (default: none) |
| `competing_risk(iv, parent, contact, state)` | Per infector–contact pair, after the infector's own hooks, when the simulation reaches each potential infection, in order of infection time | The infector and one contact | `nothing`, one [`Risk`](@ref), or a collection of them (a tuple, or any indexable iterable such as a vector) for an intervention that blocks transmission in more than one way |
| `traces_contacts(iv)` | Whenever a model decides whether to collect a case's contacts at all | Nothing | `true` if this intervention traces. The default is `true` for a type with a `trace_contacts!` method of its own; you need not write it |
| `traces_source(iv)` | Whenever the simulation decides whether to make the second, backward `trace_contacts!` call | Nothing | `true` if this intervention traces a case back to its own infector. Default `false`; [`SourceTracing`](@ref) declares it, since this is not inferred the way `traces_contacts` is |
| `removes_source(iv)` | After the backward `trace_contacts!` call, when the simulation decides whether to trace forward again from the infector | Nothing | `Bool`: whether the backward call can remove the infector, so that a rule such as `OnIsolation()` now makes it eligible to trace forward. Default `true`; declare `false` if it never removes the infector. [`SourceTracing`](@ref) asks its action, and `removes_source(::MyAction) = false` says an action of your own removes nobody, as `FlagOnly` and `RecordOnly` do. A wrapper asks the intervention it wraps |
| `gates_on_population_clock(iv)` | When a household branching process (`household_offspring`) is built | Nothing | `Bool`: whether the intervention's effect depends on the population's clock or case count, as [`Scheduled`](@ref), [`CapacityConstrained`](@ref) and [`HeldCapacity`](@ref) do. A model with no such clock refuses an intervention that answers `true`. Default `true`; declare `false` for a type that uses neither. A wrapper asks the intervention it wraps |
| `action_candidates(iv, state, current, traced, is_pending, members, contacts)` | Once per case, for an intervention with an `intervention_actions` method, to choose its candidates | The settled case, the people tracing reached from it (or `nothing`), `is_pending(id)` to ask whether a person is not yet settled, the ids of everyone in the run and the model's contacts | A vector of candidates. The default is the case and the contacts it can still reach; [`GroupVaccination`](@ref) defines its own method that offers the members of the group of the case, and [`RingVaccination`](@ref) also offers the contacts tracing reached that have already settled. An intervention that can reach anyone not yet settled iterates over `members`, which costs time proportional to the size of the run for each case |
| `acts_on_population(iv)` | Once, before the simulation processes any case, and for each contact a branching process creates | Nothing | `Bool`: whether this intervention's actions belong to the whole population rather than a case's contacts or group, so `intervention_actions` is called once, upfront, with every member. Default `false`; [`MassVaccination`](@ref) declares it |
| `offers_when_due(iv)` | With `acts_on_population`, on a network or household model, when the actions are queued | Nothing | `Bool`: whether each action is offered on its own date, to those still susceptible then, to avoid spending a limited resource on someone already infected. Default `false`: actions are admitted before the race starts. Define it `true` for a wrapper of your own that rations a budget. A wrapper defers to the intervention it wraps. [`CapacityConstrained`](@ref) answers `true` only for a finite budget |
| `needs_contacts(iv)` | Whenever the simulation decides whether an intervention can be offered actions on a model that names no contacts | Nothing | `Bool`: whether this intervention's candidates come from the model's named contacts. Default `true`, the conservative choice; [`GroupVaccination`](@ref) declares `false`, since its candidates come from a case's group |
| `has_effect(iv)` | Once per intervention type, when a `ModelSpec` is built | Nothing | `Bool`: whether the intervention can change a simulation or a likelihood. The default is `true` for a type with a method of its own, with the right number of arguments, for a hook it can act through, such as `competing_risk` or `trace_contacts!`; `ModelSpec` warns on `false` |
| `time_aware(iv)` | Once, when a [`Scheduled`](@ref) is built around the intervention | Nothing | `Bool`: whether `Scheduled` runs the intervention and undoes what falls outside its window with `reset!`, rather than gating it up front. Inferred when a `ModelSpec` is built: `true` for a type with an `intervention_time` method of its own. Define it only to override the inferred answer. A wrapper asks the intervention it wraps |
| `resolves_under_capacity(iv)` | When [`CapacityConstrained`](@ref) or [`HeldCapacity`](@ref) is built or resolves a case | Nothing | `Bool`: whether the intervention writes its effect in `resolve_individual!` (rationed by `reset!`) rather than proposing it as an action. Inferred when a `ModelSpec` is built: `true` for a type with its own `capacity_key` and `resolve_individual!` methods. Define it only to override the inferred answer. A wrapper asks the intervention it wraps |
| `discovers_actions(iv)`, `proposes_actions(iv)` | Whenever the simulation decides whether to offer an intervention candidates per settled case | Nothing | `Bool`: whether the intervention finds actions of its own, and whether it is offered candidates (`false` for `acts_on_population`). `discovers_actions` is inferred when a `ModelSpec` is built: `true` for a type with an `intervention_actions` method of its own. Define it only to override the inferred answer. A wrapper asks the intervention it wraps |
| `has_competing_risk(iv)` | When the race is set up | Nothing | `Bool`: whether the intervention can supply a `competing_risk`, so the race keeps fallback proposals for a blocked contact. The default is `true` for a type with a `competing_risk` method of its own, which includes every wrapper |
| `infectious_removal_time(iv, individual)` | Every built-in model: when a case's infectious period is closed | A person | The time this intervention removes them from onward transmission (default `Inf`) |
| `on_infection_settled!(iv, individual, state, rng)` | Every built-in model: once a case's infection time is fixed, before its onset or clinical transitions read it | The case, and the random number generator to use | `nothing`; sets values on the case (default: does nothing) |
| `on_late_trace!(iv, individual, state)` | Every built-in model: for each contact a case offers to tracing whose own infection is already settled, because they were infected before that case, for the infector a case is traced back to, and for the case itself when that infector's contacts are then traced. Called even when the trace did not reach them | The person | `nothing`; acts on what the trace recorded, as `Isolation` does for a flag (default: does nothing) |
| `standing_effect(iv, individual)` | `Scheduled` and the capacity wrappers: before a late trace is passed on | The person | The effect in force, as a value `reinstate_effect!` can put back, or `nothing` (default). Without it these wrappers pass on no late trace for a person whose effect already stands |
| `reinstate_effect!(iv, individual, state, effect)` | `Scheduled` and the capacity wrappers: after refusing the effect a late trace moved | The person and what `standing_effect` returned | `nothing`; puts that effect back (default: does nothing) |
| `risk_applies(iv, route)` | Every built-in model choosing the risks for a route or infectiousness window | The route's `RouteWindow`, or `nothing` for an introduction from outside | `Bool`; default `true` |
| `standing_block(iv)` | Fixed-population models deciding whether a certain block ends a pair's contacts for good | Nothing | `Bool`; default `false` |
| `may_lapse(iv)` | Fixed-population models deciding whether a certain block ends a pair's contacts for good | Nothing | `Bool`; default `false`. A wrapper that can lift a block, such as a seasonal closure, returns `true`; `Scheduled` does and the rest of the wrappers forward it |
| `prevents_contact(iv)` | Every built-in model, when an infection the intervention blocks is decided: whether the contact is kept or dropped | Nothing | `Bool`: whether a contact this intervention blocks never happened, so is left out of [`contacts`](@ref) and out of the reach of tracing. Default `false`; [`Isolation`](@ref) and [`Quarantine`](@ref) default to `true` and take it as a keyword |
| `analytic_offspring_effect(iv, offspring)`, `analytic_offspring_effect(iv, offspring, spec)` | When an analytical function such as [`extinction_probability`](@ref) is called on a `ModelSpec` holding the intervention | The offspring distribution without the intervention (the three-argument form also receives the `ModelSpec`, for an effect that needs more than the offspring law) | The offspring distribution a case has under the intervention, or `nothing` if it has no closed form for these settings. With `nothing`, or without a method of either arity, the function stops with an error |
| `analytic_asymptomatic_share(iv)` | When the closed form of [`Isolation`](@ref) is used on a `ModelSpec` holding the intervention | Nothing | The share of cases the intervention makes asymptomatic, on top of `prob_asymptomatic`, or `nothing` if it has no closed form for these settings. Default `0.0`; an intervention for which `removes_onsets` is `true` (also inside a wrapper) is refused with an error. [`MassVaccination`](@ref) defines it |
| `removes_onsets(iv)` | When the closed form of [`Isolation`](@ref) is used on a `ModelSpec` holding the intervention | Nothing | `Bool`: whether the intervention can leave a case with no symptom onset. Default `false`; a vaccine answers `true` for a non-zero `symptomatic` entry in its `disease_efficacy`. The closed form refuses such an intervention unless it defines `analytic_asymptomatic_share` |
| `required_transitions(iv)` | Once per intervention, when a `ModelSpec` is built | Nothing | A tuple of the transitions the `progression` must hold for the intervention to act: types such as `Testing`, or pairs such as `Testing => :pcr` for the step with that `name`. Default `()`; a model without one is an `ArgumentError`. [`Isolation`](@ref) combines the answer of its trigger with `Testing` when its `test_sensitivity` is a `Testing` step |
| `trait_components(iv)` | Once per intervention, when a `ModelSpec` is built | Nothing | A tuple of the parts whose own hooks answer the inferred traits (`traces_contacts` and the others) for the intervention. Default `()`; a wrapper returns what it wraps and `ContactTracing` and `SourceTracing` their action. Define it for an intervention that holds a `TraceAction` or another part of its own |

`analytic_offspring_effect` is for the rare intervention whose effect on the
offspring distribution is exact in closed form. One that cuts every case's R
by a fixed proportion `p` turns `NegBin(R, k)` into `NegBin((1 - p) * R, k)`,
and its method returns that; return a `Poisson`, a negative binomial, or a
[`GeneratingFunctionOffspring`](@ref) built from the effect's own generating
function, the forms the analytical functions accept. [`MassVaccination`](@ref)
has such a method for a campaign already complete before the simulation
starts. Most interventions still have no such form: contact tracing's and
ring and group vaccination's effects depend on who they reach and when, and
have no method. `Isolation`'s effect on R depends on how its timing overlaps
the generation time, which is a mixture over the isolation time rather than a
fixed proportion; it defines the three-argument form to build that mixture
from the model's generation time and incubation period, and its own docstring
sets out the limits of this (a custom eligibility rule, say, still has no
closed form). [`extinction_probability`](@ref),
[`epidemic_probability`](@ref), [`probability_contain`](@ref) and the other
[analytical functions](analytical.md) stop with an error on a `ModelSpec` that
holds an intervention with no method of either arity, and their error points
to simulating the model instead. The border closure from [Extending
EpiBranch](@ref "A custom intervention: closing a border") is one of these.

An effect can be exact for some settings only. Return `nothing` for the others:

```julia
struct PartialClosure <: EpiBranch.AbstractIntervention
    start_time::Float64
    reduction::Float64
end

function EpiBranch.competing_risk(iv::PartialClosure, parent, contact, state)
    return Risk(event_time = iv.start_time, block_probability = iv.reduction)
end

function EpiBranch.analytic_offspring_effect(iv::PartialClosure, offspring)
    iv.start_time <= 0 || return nothing    # exact only if closed throughout
    return scale_distribution(offspring, 1 - iv.reduction)
end
```

[`chain_size_distribution`](@ref) and the chain-size and chain-length
likelihoods then simulate, where the closure acts through its `competing_risk`
method, and [`extinction_probability`](@ref) and the other
analytical functions stop with an error that names the intervention. An error
thrown by the method, an `ArgumentError` included, reaches the user.

The [`AbstractIntervention`](@ref) docstring and the
[Extension reference](@ref "Continuous-time models: further details") have the
remaining details for the continuous-time models.

## Hooks by model

Every model, built in or written against `generate_offspring` or
`contacts_of`, decides each potential infection, a drawn time for an infector
and a contact, in order of infection time, and calls every hook. A `Risk` can
act on that infection, as can the end of the infectious period. Forward
contact tracing needs a model that can name the contacts of each case. Every
built-in model can.

In practice:

- An intervention that **removes** a case from transmission (isolation,
  quarantine once traced, hospitalisation) works on every model, because it
  shortens the infectious period, which every model has.
- An intervention that blocks each contact with some probability (a leaky
  vaccine, partially effective prophylaxis) also works everywhere, and so do
  per-person susceptibility and infectiousness. Each potential infection is
  put to the risks when the simulation reaches it, in order of infection
  time, at the time drawn for it. On a fixed-population model a blocked
  contact does not transmit, and the pair keeps meeting: the pair's next
  contact is drawn later. On a branching process, or for an exposure a model
  names through `contacts_of`, the blocked contact is lost.
- [`SourceTracing`](@ref) quarantines whichever case it finds, so it is a
  removal too, and reaches every built-in model: a case's infector is read
  off the transmission tree rather than the model's own contact structure. It
  works on a branching process too: the infector's contacts are already drawn
  by the time it is found, but those not yet infected are blocked once it is
  quarantined.

- On a network or household model, `loglikelihood(data, spec)` refuses any
  part of `spec` the likelihood cannot represent: a per-contact block that
  does not come from a recorded removal stretch (`RingVaccination`'s
  `post_exposure_efficacy`, say), or an effect not declared through
  `infection_likelihood_compatible`, `susceptibility_components` or
  `infectiousness_scaling`. Complete
  and leaky isolation are both fitted exactly (the latter through
  [`EpiBranch.removal_block_probability`](@ref EpiBranch.removal_block_probability)),
  and so is vaccination within the limits listed in [Likelihood
  compatibility](@ref), when the fit is given the same `spec` as the
  simulation. Fitting with the bare model, or with a `spec` that leaves the
  intervention out, gives no error and disagrees with the simulation.
- An intervention with an `intervention_actions` method is offered its
  actions once each case settles, narrowed to the case and the contacts it can
  still reach. One that chooses its own candidates, such as everyone not yet
  infected, writes a method of `EpiBranch.action_candidates`. Such actions
  must work without knowing the infection time of a contact not yet infected,
  and must not change a case already settled. That narrowing needs a model
  that can name contacts, unless the intervention
  declares `EpiBranch.needs_contacts(iv) = false`, as group vaccination does,
  since its candidates come from a case's group rather than its contacts. A
  branching process also offers such an intervention each contact as it is
  created, with that contact alone as the candidate, so a group's dose reaches
  a member who joins it later. Those actions are admitted at any finite time,
  even one before the clock, since nothing about the new person is settled. Ring
  vaccination admits a dose for a contact not yet exposed as though any
  `eligibility_window` were open, and withdraws it through
  `EpiBranch.on_infection_settled!` once that contact's own infection settles
  and the window turns out not to cover it.
  `EpiBranch.acts_on_population(iv) = true` instead offers the actions once,
  before any case settles, to every member, and to each contact a branching
  process creates; [`MassVaccination`](@ref) declares it, since its rollout
  depends on nothing about who infected whom.
- **Contact tracing** needs both: its action is a removal, so it applies on
  every model, but it has to know who a case's contacts were. A branching
  process knows the contacts each case made. A fixed-population model must
  supply them: the model reports `EpiBranch.supplies_contacts(model) = true`
  and passes a `contacts` function. That function returns contact ids, or
  `(id, time)` pairs when some contacts arise only after the case's infection,
  such as at a funeral (`contacts_from = :died` on a `RoutedNetwork` route).
  `time` is when each person became a contact, and `ContactTracing` starts that
  contact's trace delay no earlier than then. A network names a person's
  neighbours and a household its members; the homogeneous and mixing models
  record the contacts drawn by each case in its infectious window.

### Order of steps on the two kinds of model

On both kinds of model a contact is traced when its *infector* is settled,
before the contact's own clinical transitions and `resolve_individual!` run. An
intervention that writes onto a contact must therefore not assume the contact
has nothing written yet, and one that reads a contact's own values must not
assume they are already set. On the fixed-population models even the contact's
infection time and onset are not yet known. `Isolation` therefore treats a
quarantine already in place as a competing route to isolation and keeps the
earlier time.

On the built-in models tracing reaches only contacts whose own infection is not
yet settled. Once a case is settled, its infectious period and onward
transmissions are fixed, so a trace arriving afterwards has nothing left to
shorten.

What an intervention can rely on:

- `resolve_individual!` runs on a case before it infects anyone, so a risk can
  read what `resolve_individual!` wrote on the infector.
- A case's `trace_contacts!`, `intervention_actions` and `keep_active` run
  before any of its contacts is known to be infected or not, so a risk can read
  what they wrote on the contact (for example `:vaccination_time`).
- Every intervention's `trace_contacts!` for a case runs before any
  intervention's `intervention_actions` for it, so ring vaccination reads what
  tracing wrote, whatever the order of the list.
- Otherwise interventions apply in the order of `interventions = [...]`, and
  each sees what earlier interventions wrote for the same case.
- `keep_active` runs before its contacts are known to be infected, so choose by
  what tracing wrote, as `ContactTracing` does, not by `:infected`. A contact
  it keeps that is then infected goes on as a case anyway.

On the built-in models, the transmission time a `Risk` is compared with is the
potential infection time drawn for that pair.

## The hooks in the built-in interventions

These simplified versions of the package source show one hook each. They call
internal functions and do not run on their own. The full source is in
`src/interventions/`.

`initialise_individual!`: `ContactTracing` sets the two values it keeps on
every new person, where code reading them later always finds a value.

```julia
function initialise_individual!(::ContactTracing, individual, state)
    individual.state[:traced] = false
    individual.state[:quarantined] = false
    return nothing
end
```

`resolve_individual!`: `Isolation` works out when the case is isolated, from
its onset time plus a sampled delay, and takes an earlier isolation time if
contact tracing found the case first. It then draws how long the isolation
lasts from its `duration` and passes the end to `set_isolated!` as
`release_time`. `x || return nothing` means "stop here unless `x` is true".

```julia
function resolve_individual!(iso::Isolation, individual, state)
    onset = onset_time(individual)
    # Self-isolation after a positive test.
    test_time = if is_test_positive(individual)
        onset + sample_value(iso.delay, state.rng, individual)
    else
        Inf
    end
    # A contact traced before its onset was known has only the bare trace
    # time, so hold it back to the onset.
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

`trace_contacts!`: `ContactTracing` goes through the contacts a case reached
and applies its trace action (`Quarantine`, `FlagOnly` or `RecordOnly`) when the contact is
eligible and is reached. The trace is timed from
[`trigger_time`](@ref EpiBranch.trigger_time), which for a policy based on
isolation is the recorded isolation, so an isolation that does not count as a
detection starts no trace. Leaving out the depth of the ring and the contacts'
`not_before` times, it reads:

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

The last call tells a `CapacityConstrained` sharing the action's resource that
it was used, and does nothing when none is.

A tracing rule is a subtype of `TraceRate` with a method of
[`traces`](@ref EpiBranch.traces). The method returns the draw, zero for a
contact that is not traced and nonzero for one that is, and the engine tests it
with `iszero`. A `Bool` still works.

A tracer of another shape works with the built-in ones through three public
functions. To have a [`CapacityConstrained`](@ref) or [`HeldCapacity`](@ref)
around it ration what it does, it collects its follow-up actions in a vector of
[`EpiBranch.InterventionAction`](@ref) and ends its `trace_contacts!` with
[`EpiBranch.admit_trace_actions!`](@ref)`(tracer, state, actions)`, which
admits them against the budget of the wrapper when there is one. When a ring of
contact tracing passes through an already-infected neighbour, it calls the
`trace_contacts!` of every intervention from that neighbour, and
[`EpiBranch.is_ring_hop`](@ref)`(infector)` is `true` there: a tracer that
starts a trace from each eligible case reads it to trace from the neighbour as
a ring member only. [`EpiBranch.walk_origin`](@ref)`(infector)` gives the case whose walk is running, and [`EpiBranch.walk_hops`](@ref)`(member)` gives the number of hops from that case to the member. To have [`Isolation`](@ref) isolate a traced contact when
symptoms begin, as `FlagOnly` does, call
[`EpiBranch.flag_for_isolation!`](@ref)`(contact, time)`.

`competing_risk`: see [A custom intervention: closing a border](@ref).

## Checking your intervention

Every hook has a default, so an intervention defines only the hooks it needs.
Building a `ModelSpec` warns, naming the hook where it can, about a method
written with a number of arguments no call uses, and about one written without
the `EpiBranch.` prefix, which defines a new function of the same name instead
of a method of the package's own. An intervention with no hook method at all
gets a warning listing every hook. One that acts through something the check
does not read, such as a function of your own package, defines
`EpiBranch.has_effect(::MyIntervention) = true` to silence it. The warning
appears once for each intervention type and set of methods.

None of this can tell an intervention that leaves a hook out on purpose from one
missing a hook it needs. Three checks for the rest:

- Run a small simulation (`max_cases = 50`) with and without your intervention.
  If the results look the same, your `competing_risk` or `trace_contacts!` is
  probably not being called for the people you expect.
- Declare the values your intervention needs with `required_fields` (see
  [Requiring values on each person](@ref)), so the simulation stops with an
  error at the start when nothing sets them.
- After a small run, look at `individuals(state)[1].state` to confirm your hook
  wrote the values that later steps read.

## Combining with built-in interventions

A custom intervention combines with the built-in ones. Here the border closure
from [Extending EpiBranch](@ref "A custom intervention: closing a border") is added
to isolation of symptomatic cases. Each case infects a number of people drawn
from `NegBin(2.5, 0.16)` (mean R = 2.5, dispersion k = 0.16), the generation
time is `Exponential(5.0)` (mean 5 days), the incubation period is
`LogNormal(1.5, 0.5)` (mean and standard deviation of the log, in days) and
isolation starts 2 days after onset on average:

```@example interventions_dev
using EpiBranch
using Distributions
using StableRNGs

struct BorderClosure <: AbstractIntervention
    start_time::Float64
    leakage::Float64
end

function EpiBranch.competing_risk(bc::BorderClosure, parent, contact, state)
    parent.state[:region] == contact.state[:region] && return nothing
    return Risk(event_time = bc.start_time, block_probability = 1.0 - bc.leakage)
end

attrs = [
    clinical_presentation(incubation_period = LogNormal(1.5, 0.5)),
    (rng, ind) -> (ind.state[:region] = rand(rng, (:north, :south))),
]
iso = Isolation(delay = Exponential(2.0), duration = 7.0)
process = BranchingProcess(NegBin(2.5, 0.16), Exponential(5.0))

isolation_only = simulate(ModelSpec(process; interventions = [iso], attributes = attrs),
    200; max_cases = 500, rng = StableRNG(42))
with_closure = simulate(
    ModelSpec(process; interventions = [iso, BorderClosure(10.0, 0.05)], attributes = attrs),
    200; max_cases = 500, rng = StableRNG(42))
(isolation_only = containment_probability(isolation_only).proportion,
 with_closure = containment_probability(with_closure).proportion)
```

Adding the closure raises the proportion of outbreaks contained, because from
day 10 most transmission between regions is blocked on top of what isolation
prevents.

## Eligibility for contact tracing

[`ContactTracing`](@ref) decides which cases have their contacts traced
through an eligibility policy, such as `OnSymptomOnset()` or
`OnLabConfirmation()`, and policies combine with `&`, `|` and `!` (see
[Isolation and contact tracing](interventions.md)). A policy the built-ins cannot express is a
type subtyping `EpiBranch.TraceEligibility` with one `is_eligible` method,
which receives the infector, the contact and the simulation state. It then
combines with the operators like a built-in policy.

Here only symptomatic infectors aged 65 or over have their contacts traced:

```@example tracing_dev
using EpiBranch
using Distributions
using StableRNGs

struct SymptomaticOver65 <: EpiBranch.TraceEligibility end

function EpiBranch.is_eligible(::SymptomaticOver65, infector, contact, state)
    !EpiBranch.is_asymptomatic(infector) && get(infector.state, :age, 0) >= 65
end

attrs = [clinical_presentation(incubation_period = LogNormal(1.5, 0.5)),
    demographics(age_distribution = Normal(50, 20))]
iso = Isolation(delay = Exponential(2.0), duration = 7.0)
process = BranchingProcess(NegBin(2.5, 0.16), Exponential(5.0))
n_traced(runs) = sum(s -> count(ind -> get(ind.state, :traced, false), individuals(s)), runs)

everyone = ContactTracing(OnSymptomOnset(), 0.7, Exponential(1.0), Quarantine(duration = Inf))
older_only = ContactTracing(SymptomaticOver65(), 0.7, Exponential(1.0), Quarantine(duration = Inf))
traced_all = simulate(ModelSpec(process; interventions = [iso, everyone], attributes = attrs),
    100; max_cases = nothing, max_generations = 4, rng = StableRNG(5))
traced_older = simulate(ModelSpec(process; interventions = [iso, older_only], attributes = attrs),
    100; max_cases = nothing, max_generations = 4, rng = StableRNG(5))
(all_symptomatic = n_traced(traced_all), symptomatic_over_65 = n_traced(traced_older))
```

The runs stop after four generations (`max_generations = 4`, with
`max_cases = nothing`), which leaves every contact of the earlier cases
decided; a run stopped at `max_cases` would also count contacts traced before
their infection was decided. With ages drawn from `Normal(50, 20)`, nearly a
quarter of infectors are 65 or over, so far fewer contacts are traced, even
though the outbreaks under the narrower policy grow larger. Combined with a built-in policy,
`SymptomaticOver65() | OnLabConfirmation()` traces the contacts of older
symptomatic cases and of every laboratory-confirmed case.

## Releasing a quarantine early

To release a quarantined contact after a negative test, a policy needs
a test date and a result that depends on the infection status of the contact,
in addition to the `duration` of `Quarantine`.
`ContactTracing` quarantines a traced contact the moment *its own infector*
settles, which on every built-in model happens before the contact's own
infection is decided (see [Order of steps on the two kinds of
model](@ref)), so `duration` cannot read whether the contact would test
positive.

A [`EpiBranch.TraceAction`](@ref) can propose further actions on top of what
[`EpiBranch.apply_trace!`](@ref) already did, through
[`EpiBranch.intervention_actions`](@ref), exactly as a plain intervention
does; `ContactTracing` forwards to it. It can also read what settles once the
contact's own infection is fixed, through
[`EpiBranch.on_infection_settled!`](@ref), again forwarded by
`ContactTracing`. A removal `apply_trace!` recorded with
[`EpiBranch.record_removal!`](@ref) can then be shortened with
[`EpiBranch.revise_removal!`](@ref) once that is known.

Here `TestAndRelease` quarantines a traced contact for `duration` days,
proposes a test `test_day` days after the trace, and, once the contact's own
infection is settled, shortens the quarantine to end at the test's day if it
comes back negative:

```@example quarantine_release
using EpiBranch
using Distributions
using StableRNGs

const TEST_RELEASE_STRETCHES = :test_release_stretches

struct TestAndRelease{S} <: EpiBranch.TraceAction
    duration::Float64
    test_day::Float64
    sensitivity::S
end

function EpiBranch.apply_trace!(ta::TestAndRelease, contact, state, trace_time, rng)
    contact.state[:traced] = true
    contact.state[:quarantined] = true
    isfinite(trace_time) || return nothing
    handle = EpiBranch.record_removal!(
        contact, trace_time, trace_time + ta.duration; key = TEST_RELEASE_STRETCHES
    )
    contact.state[:_release_handle] = handle
    return nothing
end
EpiBranch.removal_gap_host_times(::TestAndRelease) = (TEST_RELEASE_STRETCHES,)

function EpiBranch.intervention_actions(ta::TestAndRelease, state, candidates)
    actions = EpiBranch.InterventionAction[]
    for ind in candidates
        haskey(ind.state, :_release_handle) || continue
        get(ind.state, :_test_claimed, false) && continue
        test_time = ind.state[:trace_time] + ta.test_day
        claim! = function (person, at, st)
            person.state[:_test_claimed] = true
            person.state[:_test_time] = at
            return nothing
        end
        push!(
            actions,
            EpiBranch.InterventionAction(ind, test_time, (p, at, st) -> nothing; claim!)
        )
    end
    return actions
end
EpiBranch.capacity_key(::TestAndRelease) = :_test_claimed
EpiBranch.capacity_time_key(::TestAndRelease) = :_test_time

function EpiBranch.on_infection_settled!(ta::TestAndRelease, ind, state, rng)
    get(ind.state, :_test_claimed, false) || return nothing
    handle = get(ind.state, :_release_handle, nothing)
    handle === nothing && return nothing
    sens = EpiBranch.sample_value(ta.sensitivity, rng, ind)
    negative = !is_infected(ind) || rand(rng) >= sens
    negative && EpiBranch.revise_removal!(ind, handle; release = ind.state[:_test_time])
    return nothing
end
```

`intervention_actions` proposes the test once per trace for its scheduled
date. It claims the test immediately to prevent a later trace of the same
contact from proposing it again; `claim!` runs at admission, as
[`RingVaccination`](@ref) records a dose. `on_infection_settled!` reads that
claim once the contact's own infection is fixed: `is_infected` is reliable
there, but not before. A contact who is never infected keeps the removal
that `apply_trace!` recorded. Its release time has no effect because
the contact makes no transmissions.

Here a contact is infected on day 0.01, almost as soon as it is exposed.
Tracing reaches it two days after symptom onset in the infector,
well after the infection:

```@example quarantine_release
clinical = clinical_presentation(incubation_period = Dirac(1.0), prob_asymptomatic = 0.0)
model = ModelSpec(
    BranchingProcess(Dirac(1), Dirac(0.01));
    interventions = [
        ContactTracing(OnSymptomOnset(), 1.0, Dirac(2.0), TestAndRelease(14.0, 3.0, 0.0)),
    ],
    attributes = clinical)
state = simulate(model; n_initial = 1, max_generations = 1, rng = StableRNG(1))
contact = individuals(state)[2]
(infected_at = contact.infection_time, traced_at = contact.state[:trace_time],
 released_at = only(EpiBranch.removal_stretches(contact, TEST_RELEASE_STRETCHES))[2])
```

The contact is traced on day 3, but its test (`sensitivity = 0.0` here always
misses the infection) releases it on day 6 rather than holding it for the
full 14-day `duration`. With a `sensitivity` of 1, the test would correctly
be positive and quarantine would last for the full duration.

`capacity_key` and `capacity_time_key` make the test itself subject to
[`CapacityConstrained`](@ref) exactly as `Quarantine`'s own follow-up already
is (see [Capacity limits](@ref)): wrap the `ContactTracing` holding
`TestAndRelease` to cap how many tests, and so how many early releases, a
day's budget allows.

## Ending an infection early

A treatment that ends an infection before symptom onset, such as a
post-exposure antiviral, calls [`EpiBranch.abort_infection!`](@ref) with the
time the infection ends. On every transmission model the case then transmits
nothing from that time, never develops symptoms (so it is never isolated on
symptoms) and has no clinical transitions from that time on (see [Individual
state and reserved keys](@ref)).

Here every exposed contact is treated and its infection ends `delay` days after
exposure, unless symptoms would start first:

```@example interventions_dev
struct Antiviral <: AbstractIntervention
    delay::Float64
end

function treat!(av::Antiviral, ind)
    incubation = get(ind.state, :incubation_period, NaN)
    ends = ind.infection_time + av.delay
    if !isnan(incubation) && ends >= ind.infection_time + incubation
        return nothing    # symptoms start before the treatment would work
    end
    return EpiBranch.abort_infection!(ind, ends)
end

# Each case, once its infection time is fixed.
function EpiBranch.on_infection_settled!(av::Antiviral, ind, state, rng)
    return treat!(av, ind)
end
```

Every built-in model calls `on_infection_settled!` once a case's infection time
is fixed, before its onset or clinical transitions read it. A model written
against `generate_offspring` or `contacts_of` does not call it. To treat
contacts there, add a `trace_contacts!` method that calls `treat!` on each
contact at its potential infection time, before the contact is known to be
infected; a contact that turns out to be infected at or after the time the
treatment ends it, or not at all, keeps no record of the treatment.

## Susceptibility and infectiousness are risks too

A person's own susceptibility and an infector's infectiousness are handled the
same way as an intervention: as risks that can block a transmission.
`competing_risk` is the single way to block a
transmission, whether the reason is a vaccine, a border closure or the
person's own susceptibility.

Six built-in risks are always present:

- [`EpiBranch.HostSusceptibility`](@ref) blocks with probability
  `1 - susceptibility` of the contact. A contact with susceptibility 0.3
  escapes 70% of exposures.
- [`EpiBranch.InfectorInfectiousness`](@ref) blocks with probability
  `1 - infectiousness` of the infector.
- [`EpiBranch.InfectiousSource`](@ref) blocks every transmission from someone
  who is not infected. A ring of contact tracing can reach the contacts of
  someone never infected (see [Following up contacts who were not
  infected](@ref)), but only infected people make exposures, so it has nothing
  to block on the built-in models.
- The end of an infectiousness window blocks a contact timed at or after the
  earliest `until` state of the infector's window, such as their death or
  recovery (see [Infectiousness windows](@ref)). A window with no `until`
  blocks nothing.
- [`EpiBranch.AbortedInfection`](@ref) blocks every transmission an infector
  makes from its `:infection_aborted_time`, so an infection ended by
  [`EpiBranch.abort_infection!`](@ref) stays ended after the intervention that
  ended it stops being active.
- [`EpiBranch.HostImmunity`](@ref) blocks every exposure of a contact who has
  already been infected, until [`susceptible_again_time`](@ref) is in the
  past. It does nothing for a model whose `progression` never reaches
  `:susceptible_again`. A model that does gets a new, separately recorded
  infection episode (see [Individual state and reserved keys](@ref)) instead
  of a reinfection overwriting the earlier one.

A susceptibility or infectiousness of `1.0` blocks nothing, and these risks have
no effect unless a population characteristic sets a value below one. You can
add to them with a `competing_risk` of your own. They always apply, so a risk of
your own should not apply susceptibility or infectiousness a second time.

`HostSusceptibility` and `InfectorInfectiousness` apply contact by contact on
branching processes and on models written against `contacts_of`. The other
fixed-population models apply the same two values as multipliers on the rate
of transmission instead (see [Continuous-time models: further details](@ref)),
so they do not decide them contact by contact. Of the remaining four,
`InfectiousSource` never has anything to block on any model, since the race
proposes only from cases that have settled and are infected by construction,
and the end of an infectiousness window is enforced by the window closing
rather than by `competing_risk`. `AbortedInfection` and `HostImmunity`, by
contrast, are both
resolved through `competing_risk` there: a settled member can become a target
again and is blocked by `HostImmunity` until their immunity has waned, exactly
when the `progression` reaches `:susceptible_again`, with no change needed to
the model's own `targets`/`contacts`. A risk of your own applies there as it
does on a branching process.

## Following up contacts who were not infected

Contact tracing beyond direct contacts needs the contacts of a case's
contacts, even of those never infected. `keep_active` is asked during tracing,
straight after `trace_contacts!`: return the ids of the traced contacts the
ring is traced onward from.

On a branching process whose window opens at infection, the default, a
contact's own contacts are drawn when the ring reaches it, from its potential
infection time and before its infection is decided. The ring grows through
them whether or not the contact is infected, and if it is, they are the
contacts it goes on to expose.

An offspring or generation time given as a function may read what settling the
contact writes, such as its severity, and a generation time from
[`incubation_linked_generation_time`](@ref) is such a function. With one, a
contact's own contacts are drawn only once it settles as a case, and the ring
stops at a contact who is never infected (see
[`EpiBranch.reads_settled_state`](@ref)). Once an infected contact settles,
its contacts are traced from when the ring reached it. If it is eligible for
tracing in its own right, they are traced again from its own trigger, as they
would be had they been drawn early. A window that opens on a later state, such
as `:infectious` after a latent period, has no opening time yet and waits the
same way. When any of a contact's windows waits, all of them do: the ring grows
past a contact only once, so every contact an infected contact makes has to be
known by then.

A model written against `generate_offspring` or `contacts_of` waits the same
way, unless it declares that its count, or its `contacts_of`, reads nothing
settling writes (see [`EpiBranch.reads_settled_state`](@ref)). A
`generate_offspring` model that declares this draws its count as soon as the
ring reaches a person, the way a [`BranchingProcess`](@ref) with a
`Distribution` of offspring does.

[`ContactTracing`](@ref) with `depth > 1` is the built-in intervention that
uses this: it grows the ring from its members until the ring's depth is
reached. At `depth = 2` the ring reaches the contacts of contacts, whom ring
vaccination then targets.

## Scheduling an intervention

[`Scheduled`](@ref) starts any intervention on a given day:
`Scheduled(iv; start_time = ...)`. Built-in interventions have no start-time
field of their own. `Scheduled` does not hold back `on_infection_settled!`: an
intervention that acts through that hook acts from the start of the outbreak
even when scheduled.

For an intervention that acts on each case through `resolve_individual!` or
`trace_contacts!` and defines its own `intervention_time`, `Scheduled` runs it
whether or not the schedule is active at the case's or contact's own clock,
then checks the schedule again at the time `intervention_time` reports and
undoes the effect with `reset!` if that falls outside it. An index case,
infected on day 0, is therefore still isolated by a policy starting on day 10
once their own isolation, after onset and a delay, falls on or after it (see
[Interventions that start or stop during the outbreak](@ref)). An intervention
that proposes actions (see [Proposing actions of your own](@ref)) is checked
against each action's own date the same way. One with no `intervention_time`
of its own is instead gated before it runs, exactly as `Scheduled` always
gated every hook: its default, `-Inf`, leaves `reset!` nothing to undo once
the hook has already acted.

To opt into the action's-own-time check, the intervention defines two
methods:

- `EpiBranch.intervention_time(intervention, individual)`: the time at which the
  intervention acts on the person (for example the isolation time).
- `EpiBranch.reset!(intervention, individual)`: undo its effect on the person.
- Optionally, `EpiBranch.time_aware(intervention)`: `Scheduled` infers that an intervention with an `intervention_time` method is time aware. Define it only to override that, for a type whose `intervention_time` is not paired with a `reset!`.

A simplified version of the pair `Isolation` defines:

```julia
EpiBranch.intervention_time(::Isolation, ind::Individual) = isolation_time(ind)

function EpiBranch.reset!(::Isolation, ind::Individual)
    clear_isolated!(ind)
    return nothing
end
```

A user then schedules the intervention as any other:

```julia
# The closure has no date of its own (day 0); Scheduled starts it on day 10.
Scheduled(BorderClosure(0.0, 0.05); start_time = 10.0)
```

The border closure's own `start_time` is compared with each transmission time.
`Scheduled` instead switches the whole policy on when the simulation reaches
day 10, which is how built-in interventions are started.

### A trigger of your own

`start_after` opens a schedule on a condition instead of a date, and takes any
subtype of [`AbstractTrigger`](@ref EpiBranch.AbstractTrigger). The built-in
[`Infections`](@ref) and [`ReportedCases`](@ref) are two; a trigger of your own
works without any change to `Scheduled`. It needs one method, and has
traits with defaults:

- `EpiBranch.is_triggered!(trigger, state)` says whether the condition holds
  now. The same trigger is reused across the runs of `simulate(model, n)`, so
  keep nothing on it between calls and work out any count from `state` each
  time. It is asked about 1.7 times per person, so a count that goes through
  the whole population on every call, as `ReportedCases` does, makes a run
  take time that grows with the square of the number of people. A count the
  simulation already keeps, as `Infections` reads `state.cumulative_cases`,
  costs nothing.
- `EpiBranch.trigger_can_lapse(trigger)` says whether the condition, once true,
  can turn false again. The default is `true`, the safe choice. Return `false`
  for a condition that holds for good once met, as both built-in triggers do:
  neither the case count nor the number of reports already made can fall. In a
  fit, a schedule that can close again gives up the isolation releases the
  likelihood would otherwise use.
- `EpiBranch.infection_threshold(trigger)` returns the number of infections
  after which the trigger is open, or `nothing` (the default). Define it only
  when the trigger depends on nothing but the cumulative number of infections,
  as `Infections` does: a model of counts then opens the schedule on the first
  day the cumulative infections reach that number. Any other condition would
  open the schedule at the wrong time. Leave the default for those, and the
  schedule is applied on the individual path only.
- `EpiBranch.required_transitions(trigger)` names the clinical transitions the
  model's `progression` must include for the trigger to work, `()` by default.
  Building a `ModelSpec` without one of them gives a warning naming the
  trigger, because without the transition that writes what the trigger reads
  the schedule never opens. `ReportedCases` names `Reporting`, except at
  `n = 0`, when the schedule opens before any report exists.
- `EpiBranch.required_fields(trigger)` names the population characteristics
  the trigger reads from `Individual.state`, `Symbol[]` by default.
  `Scheduled` adds these to the fields it already requires of the
  intervention it wraps (see [Requiring values on each person](@ref)), so the
  simulation's startup check catches a model missing either.

Here the border closes once 20 cases have had symptom onset:

```julia
struct TwentyOnsets <: EpiBranch.AbstractTrigger end

function EpiBranch.is_triggered!(::TwentyOnsets, state)
    return count(
        ind -> is_infected(ind) && onset_time(ind) <= state.max_infection_time,
        individuals(state)
    ) >= 20
end
EpiBranch.required_fields(::TwentyOnsets) = [:onset_time]

Scheduled(BorderClosure(0.0, 0.05); start_after = TwentyOnsets())
```

`TwentyOnsets` keeps the default `trigger_can_lapse`: a person infected a second
time draws a new onset, so the count can fall. It reads `:onset_time`, which
[`clinical_presentation`](@ref) sets, and names it with `required_fields`: a
model built without that attribute now stops at the start with an error
naming it, instead of leaving the border open for the whole run with nothing
to say why.

## Policy triggered by the outbreak

A policy that starts when the outbreak reaches a threshold needs an intervention that records the start date and a transmission rule that reads it.
Here the policy starts half a day after the second case is infected, and cuts the rate of infectious contact from 0.4 to 0.1 per day.
Transmission before the policy keeps the old rate.
For the rules a `PairKernel` follows, see [Covariates and time-varying transmission](covariate-transmission.md).

1. `struct TwoCasePolicy <: AbstractIntervention end` defines an intervention with no parameters.
2. `EpiBranch.resolve_individual!(::TwoCasePolicy, ind, state)` is run for each case once its infection time is known. For the second case, it records the policy start, its infection time plus half a day, on every person as `:policy_time`.
3. The rule reads `:policy_time` from the susceptible's record. Before any policy date is set it returns a rate of 0.4 per day; afterwards it returns a calendar that switches from 0.4 to 0.1 on the policy date.

```@example policy
using EpiBranch, Distributions, Random

struct TwoCasePolicy <: AbstractIntervention end
function EpiBranch.resolve_individual!(::TwoCasePolicy, ind, state)
    state.cumulative_cases == 2 || return nothing
    for person in individuals(state)
        person.state[:policy_time] = ind.infection_time + 0.5
    end
    return nothing
end

policy_state(ind) = (date = get(ind.state, :policy_time, Inf)::Float64,)
function policy_contact(context, source, target)
    isfinite(target.date) || return Exponential(1 / 0.4)
    return (profile = Exponential(1.0), calendar = Steps([target.date], [0.4, 0.1]))
end
policy_kernel = PairKernel(policy_contact; state = policy_state, watches = (:policy_time,))

adjacency = [[2, 3], [1, 3], [1, 2]]
progression = [Transition(:infectious; delay = 0.75),
    Transition(:recovered; from = :infectious, delay = 5.0, terminal = true)]
policy_model = ModelSpec(NetworkProcess(adjacency, policy_kernel);
    progression, interventions = [TwoCasePolicy()])
policy_run = simulate(policy_model; initial_cases = [1], rng = Xoshiro(236))
policy_data = infections(policy_run, policy_model)
policy_records = record_kernel(policy_kernel, policy_run)
pairwise_surv_loglik(policy_records, policy_data)
```

## Capacity limits

[`CapacityConstrained`](@ref) limits how many actions an intervention can take
per period, such as the doses available or the appointments a clinic can offer.
[`ContactTracing`](@ref) can be limited too when its `action` is a [`Quarantine`](@ref): a contact is still found and still grows a ring once the budget runs out, but is not quarantined until a place frees up. `FlagOnly` and `RecordOnly` have no removal to ration. Wrap tracing in [`CapacityConstrained`](@ref) to count quarantines admitted per period, or in [`HeldCapacity`](@ref) to cap how many are held at once. Your intervention defines `EpiBranch.capacity_key(iv)`, the name of the state value that records that a person used the resource by being present: a `Bool` for the vaccinations, a removal handle for `Isolation` and `Quarantine`. Any present value counts as used. `EpiBranch.capacity_time_key(iv)` names the value recording when. This
places usage in the period its date falls in, whichever intervention sharing
the same capacity gave it. Ring, group and mass vaccination use their
dose-label names.

Every proposed recipient is known before admission, including group members
found by searching a whole group. See [Intervention actions](@ref) for how to
propose actions and the rules on timing.

By default everyone draws on the same budget. To split it by the groups of the
population, such as districts or treatment centres, pass
`budget_per_period = PerGroup(...)` to `CapacityConstrained` (or `capacity =
PerGroup(...)` to `HeldCapacity`). The wrapper finds each person's group
itself, from the population of the model or, with `PerGroup(...; group_key =
:district)`, from the attribute of that name. Your intervention needs no method for it. Each group gets its own
budget with the same `period`, `unused_budget` and `priority`, tracked
independently of every other. `capacity_usage(cc, state, at, group)` reads the
usage of one group. A model
that keeps counts or compartments rather than individuals applies an
intervention only if it defines `EpiBranch.gives_group_doses`; see [Interventions
with budgets and schedules](@ref).

### Refused actions

An action `CapacityConstrained` turns away is dropped by default. Pass
`on_refusal = DeferRefused()` to book it into the first later period with room
instead. The person is served late, and the later date counts against the
budget of that period. A policy is a `RefusalPolicy` subtype with a method of
`EpiBranch.refused_action(policy, wrapper, usage, action)` that returns the
action to admit in place of the refused one, or `nothing` to drop it.

### Resources held and given back

A budget per period is spent and never returned. For a resource taken when an
action starts and given back when it ends, such as a bed, wrap the
intervention in [`HeldCapacity`](@ref) instead:

```julia
HeldCapacity(
    ContactTracing(OnSymptomOnset(), 0.8, Exponential(1.0), Quarantine(duration = 14.0));
    capacity = 20, hold = 14.0
)
```

Each admitted action takes a place from its own date for `hold` days, and is
refused, or with `on_refusal = DeferRefused()` moved to the first date a place
frees up, when that would put more than `capacity` people in a place at once.
An intervention whose action lasts a known time, such as `Isolation`, holds a
place for that long and reports it through `EpiBranch.held_for(iv, action)`
(and, for one that sets its effect directly in `resolve_individual!`, through
`EpiBranch.held_until(iv, individual)`). With the default
`hold = Inf` a place is kept until `release_capacity!(state, iv, person, at)`
gives it back; the `effect!` of an action can return a further action dated
when the stay ends that calls it. `held_usage(hc, state, at)` reports how many
places are held. A `PerGroup` capacity splits the places by group as it does for
`CapacityConstrained`.

## Requiring values on each person

If your intervention depends on values set by a population characteristic
(such as `:onset_time`), declare them with `EpiBranch.required_fields`, and the
simulation stops with a clear error at the start when they are missing:

```julia
EpiBranch.required_fields(::MyIntervention) = [:onset_time, :asymptomatic]
```

## A custom vaccination

A new vaccination differs from the built-in ones in whom it reaches and when.
What a dose does once given (`leaky_efficacy`, `all_or_nothing_efficacy`,
`disease_efficacy`, `delay_to_immunity` and `dose_label`, among others) is
described by a [`VaccineEffect`](@ref), or by an effect of your own (see [A
custom vaccine effect](@ref)), which every [`AbstractVaccination`](@ref) holds. A new
vaccination type stores one and returns it from `EpiBranch.vaccine_effect`; the
rest of the vaccination code reads these parameters only through that method.
The new type then gets, without further code:

- `initialise_individual!`, which records every person as unvaccinated
  (`:vaccinated` and `:vaccination_time`, named after the `dose_label`) unless
  a population characteristic already recorded a dose, such as one from an
  earlier campaign;
- `competing_risk`, the reduced susceptibility described in
  [`AbstractVaccination`](@ref);
- the checks on dose schedules made when a `ModelSpec` is built, so a later
  [`RingVaccination`](@ref) can name its dose in `requires_dose`.

A prerequisite other than a single named dose, such as "either of two primes",
is a type of your own passed as `requires_dose`. Define
`EpiBranch.has_required_dose(rule, ind, vacc_t)` to say whether `ind` meets
it by `vacc_t`, and `EpiBranch.required_dose_labels(rule)` to return the doses
the rule reads. The model uses the labels to check the order of the stack.

```julia
struct EitherDose
    first::Symbol
    second::Symbol
end
EpiBranch.has_required_dose(r::EitherDose, ind, t) =
    EpiBranch.has_required_dose(r.first, ind, t) || EpiBranch.has_required_dose(r.second, ind, t)
EpiBranch.required_dose_labels(r::EitherDose) = (r.first, r.second)
```

It adds an `intervention_actions` method choosing whom to vaccinate and when,
returning one `EpiBranch.dose_action(v, ind, time)` for each person it will
dose. That is the same action protocol the built-in vaccinations use, so
[`Scheduled`](@ref) wraps your vaccination as it wraps a
[`MassVaccination`](@ref), and [`CapacityConstrained`](@ref) does once the type
defines the two keys described in [Capacity limits](@ref). The simulation puts
the actions through those limits itself. A dose
admitted this way writes the per-dose values listed in [Individual state and
reserved keys](@ref) and draws what the effect draws for that person (for a
[`VaccineEffect`](@ref), `leaky_efficacy`, `disease_efficacy` and
`delay_to_immunity`), whether they were given as numbers,
distributions or functions.

Here a campaign on day 10 reaches everyone aged 60 or over. `kwargs...` passes
any further keywords on, as `...` does in R:

```@example interventions_dev
struct OlderAdultVaccination{V <: VaccineEffect, B} <: AbstractVaccination
    effect::V
    min_age::Int
    campaign_time::Float64
    booster_uptake::B
end

function OlderAdultVaccination(; min_age, campaign_time, booster_uptake = 0.0,
        kwargs...)
    OlderAdultVaccination(VaccineEffect(; kwargs...), min_age, campaign_time,
        booster_uptake)
end

EpiBranch.vaccine_effect(v::OlderAdultVaccination) = v.effect
EpiBranch.required_fields(::OlderAdultVaccination) = [:age]

function EpiBranch.intervention_actions(v::OlderAdultVaccination, state, candidates)
    actions = EpiBranch.InterventionAction[]
    for ind in candidates
        ind.state[:age] >= v.min_age || continue
        push!(actions, EpiBranch.dose_action(v, ind, v.campaign_time))
    end
    return actions
end

older = OlderAdultVaccination(min_age = 60, campaign_time = 10.0,
    leaky_efficacy = 0.8, delay_to_immunity = 14.0)
older_model = ModelSpec(BranchingProcess(NegBin(2.5, 0.16), Exponential(5.0));
    interventions = [older], attributes = demographics())
older_results = simulate(older_model, 50; max_cases = 200, rng = StableRNG(1))
n_people = sum(s -> length(individuals(s)), older_results)
n_vaccinated = sum(s -> count(is_vaccinated, individuals(s)), older_results)
(vaccinated = n_vaccinated, people = n_people)
```

Only contacts aged 60 or over are vaccinated, and the vaccinated make up a
minority of the people in these outbreaks.

Passing the keywords on to `VaccineEffect` lets the constructor take the same
effect keywords as the built-in vaccinations. A parameter describing what a
dose does belongs in `VaccineEffect`, where every vaccination gains it at once;
a parameter describing whom a dose reaches belongs on the new type.

An effect only your vaccination has is a field of the type (`booster_uptake`
above). Its per-dose draw is recorded by a method of
`EpiBranch.record_effect_draws!`, which every dose calls. `RingVaccination`
records `post_exposure_efficacy` that way:

```julia
_booster_uptake_key(label) = Symbol("booster_uptake_", label)

function EpiBranch.record_effect_draws!(v::OlderAdultVaccination, contact, label, rng)
    EpiBranch.store_draw!(v.booster_uptake, _booster_uptake_key, label, contact, rng)
    return nothing
end
```

For a number, `store_draw!` stores nothing and `EpiBranch.dose_value` reads
the value from the vaccination itself; for a distribution or a function it
stores the draw.

### A custom vaccine effect

[`VaccineEffect`](@ref) is the built-in [`AbstractVaccineEffect`](@ref). A vaccine whose protection does not fit its parameters has an effect type of its own, which any of [`MassVaccination`](@ref), [`RingVaccination`](@ref) and [`GroupVaccination`](@ref) takes through `effect`. It defines two hooks, and the built-in effect is written with the same two:

- [`EpiBranch.draw_protection`](@ref)`(effect, rng, ind)` returns what is drawn for a person when the dose is given. It is stored on the person and handed to the second hook, so draw everything random per person here, once.
- [`EpiBranch.blocked_probability`](@ref)`(effect, draw, dt)` returns the probability that an exposure `dt` days after the dose is blocked, given that draw.

Three more have defaults: [`EpiBranch.immunity_delay`](@ref)`(effect, draw)`, the days from the dose to the immunity time that [`immunity_time`](@ref) reads (default 0), [`EpiBranch.blocked_onward_probability`](@ref)`(effect, draw, dt)`, the probability that an onward transmission `dt` days after the dose is blocked (default 0), and [`EpiBranch.disease_protection`](@ref)`(effect, draw)`, the protection against states of the progression (default none).

A dose can act on three things: the vaccinated person's own infection, the infections they go on to cause, and the course of their disease. The built-in [`VaccineEffect`](@ref) sets each with its own parameter (`leaky_efficacy`, `infectiousness_efficacy` and `disease_efficacy`), and each takes its own value. `infectiousness_efficacy` applies to every vaccinated case, whether or not the vaccine protected them against infection. An effect of your own can tie them to one per-person quantity, as in this example, where they come from an antibody titre. Each person draws a peak titre at dosing, here from a `LogNormal`. The titre halves every `half_life` days, and each effect has its own dose-response on the current titre, `titre / (titre + k)`, with its own half-saturation constant `k`: `protective` for an exposure, `onward` for an onward transmission, and one for each state of `disease`. A constant of `Inf` gives no effect:

```@example interventions_dev
struct TitreEffect{D <: Distribution, S <: NamedTuple} <: AbstractVaccineEffect
    peak::D
    half_life::Float64
    protective::Float64
    onward::Float64
    disease::S
end

function TitreEffect(peak, half_life, protective; onward = Inf, disease = (;))
    return TitreEffect(peak, half_life, protective, Float64(onward), disease)
end

response(titre, k) = titre / (titre + k)
titre_at(e::TitreEffect, peak, dt) = peak * 2.0^(-dt / e.half_life)
titre_protection(e::TitreEffect, peak, dt) = response(titre_at(e, peak, dt), e.protective)

# The peak titre of this person, drawn once when the dose is given.
EpiBranch.draw_protection(e::TitreEffect, rng, ind) = rand(rng, e.peak)

# Against infection: an exposure `dt` days after the dose.
EpiBranch.blocked_probability(e::TitreEffect, peak, dt) = titre_protection(e, peak, dt)

# Against infectiousness: an onward transmission `dt` days after the dose.
function EpiBranch.blocked_onward_probability(e::TitreEffect, peak, dt)
    return response(titre_at(e, peak, dt), e.onward)
end

# Against disease: the reduction in the probability of reaching each state of
# the progression, from the person's peak titre.
EpiBranch.disease_protection(e::TitreEffect, peak) = map(k -> response(peak, k), e.disease)
```

One person's titre then sets all three. For the same titre, the protection against infection, against infectiousness and against disease differ, because each has its own half-saturation constant:

```@example interventions_dev
all_three = TitreEffect(
    LogNormal(0.0, 0.5), 30.0, 1.0; onward = 3.0, disease = (admitted = 0.5, died = 0.2)
)
[
    (
            peak = peak,
            infection = round(EpiBranch.blocked_probability(all_three, peak, 0.0), digits = 2),
            infectiousness = round(EpiBranch.blocked_onward_probability(all_three, peak, 0.0), digits = 2),
            disease = map(x -> round(x, digits = 2), EpiBranch.disease_protection(all_three, peak)),
        )
        for peak in (0.5, 1.0, 4.0)
]
```

The shape of the dose-response and the spread of the peaks set the kind of vaccine. With a steep dose-response and a wide spread of peaks, a person is either well above the protective titre or well below it, and the vaccine is close to all-or-nothing. With a shallow dose-response and a narrow spread, everyone has about the same partial protection, and the vaccine is close to leaky. Because each person decays from their own peak, the share protected and the degree of protection wane together.

Everyone is vaccinated on day 0, and each contact is exposed once, a fixed number of days later. A contact is blocked by their own protection against infection or by their infector's protection against infectiousness. The share blocked is shown for each effect alone and for both together, and it falls as the titre decays:

```@example interventions_dev
titre = TitreEffect(LogNormal(0.0, 0.5), 30.0, 1.0)
onward_titre = TitreEffect(LogNormal(0.0, 0.5), 30.0, Inf; onward = 1.0)
both_titre = TitreEffect(LogNormal(0.0, 0.5), 30.0, 1.0; onward = 1.0)

function share_blocked(effect, days)
    model = ModelSpec(
        BranchingProcess(Poisson(2.0), Dirac(days));
        interventions = [MassVaccination(effect = effect, eligibility_time = 0.0)]
    )
    n = 3000
    state = simulate(
        model; n_initial = n, rng = StableRNG(3), stopping_rules = [MaxGenerations(1)]
    )
    contacts = count(ind -> ind.parent_id != 0, individuals(state))
    return round(1 - (state.cumulative_cases - n) / contacts, digits = 2)
end
[
    days => (
            infection = share_blocked(titre, days),
            infectiousness = share_blocked(onward_titre, days),
            both = share_blocked(both_titre, days),
        )
        for days in (5.0, 30.0, 90.0)
]
```

To fit the effect with a likelihood, add a method of [`EpiBranch.susceptibility_components`](@ref) for it. It returns the same protection as a mixture over the draw, written as hazard scalings from the immunity time recorded at the dose. The peak here is continuous, so the mixture is a grid of its quantiles, each with equal weight and a scaling whose factor `dt -> 1 - protection` follows the titre for that peak. The block also defines `infectiousness_scaling`, explained after it:

```@example interventions_dev
function EpiBranch.susceptibility_components(e::TitreEffect, host; n = 100)
    τ = get(host.state, :immunity_time, Inf)
    isfinite(τ) || return nothing
    return ntuple(n) do i
        peak = quantile(e.peak, (i - 0.5) / n)
        (1 / n) => EpiBranch.HazardScaling(τ, dt -> 1 - titre_protection(e, peak, dt))
    end
end

function EpiBranch.infectiousness_scaling(e::TitreEffect, host)
    isinf(e.onward) || throw(
        ArgumentError("a titre's effect on infectiousness is shared by every infectee")
    )
    return nothing
end

clinical_hh = clinical_presentation(incubation_period = Dirac(0.0))
household_model(effect) = ModelSpec(
    HouseholdProcess(fill(6, 100), Exponential(10.0));
    attributes = clinical_hh,
    progression = [Transition(:recovered; delay = 40.0, terminal = true)],
    interventions = [
        ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.0), FlagOnly()),
        RingVaccination(effect = effect)
    ]
)
outbreak = household_model(titre)
state = simulate(outbreak; rng = StableRNG(1))
data = infections(state, outbreak)
no_protection = TitreEffect(LogNormal(-20.0, 0.5), 30.0, 1.0)
(
    simulated = round(loglikelihood(data, outbreak), digits = 1),
    without_vaccine_effect = round(loglikelihood(data, household_model(no_protection)), digits = 1),
)
```

The simulated protection scores better than none. Without a method of `susceptibility_components` the likelihood refuses the effect with an error naming the method to add.

The effect on infectiousness has its own method, [`EpiBranch.infectiousness_scaling`](@ref)`(effect, host)`, which returns the [`EpiBranch.HazardScaling`](@ref) of the hazard the person exerts on everyone else. An effect that defines `blocked_onward_probability` has to define it too, or the likelihood refuses it. A titre with a response on infectiousness cannot be fitted, because a person's peak is shared by everyone they could infect and the likelihood cannot sum over it one susceptible at a time. The method above accepts a titre with no response on infectiousness and refuses one with a response, which can be simulated but not fitted.

### Protection that varies between people

The built-in effect takes a `Distribution` for `leaky_efficacy` and for `all_or_nothing_duration`, drawn once per person, and the likelihood integrates over it. A vaccine whose per-exposure protection is `1 - x` with `x ~ Beta(0.27, 0.49)` is `leaky_efficacy = Beta(0.49, 0.27)`, the law of `1 - x`, which is a number between 0 and 1 for each person. The [vaccination tutorial](vaccination.md) simulates it. It can then be fitted: [`pairwise_surv_loglik`](@ref) and `loglikelihood(data, model)` integrate over the Beta law by quadrature, and ForwardDiff differentiates the result in its parameters. A function `(rng, ind) -> ...` can be simulated but not fitted, since it has no law to integrate.

## Intervention actions

An intervention proposes actions, and `Scheduled` and `CapacityConstrained`
decide which go ahead. Each proposal names a person, a date and a function that
records the effect. `Scheduled` checks the date and `CapacityConstrained`
checks the budget, both before the effect is recorded.

### Schedule delivery and retain its protection

Suppose an index case makes two contacts on day 20 (`Dirac(2)` always gives 2
contacts, `Dirac(20.0)` always a generation time of 20 days). The index case
and both contacts can be vaccinated on day 10, while the campaign runs:

```@example action_delivery
using EpiBranch, Distributions, Random

process = BranchingProcess(Dirac(2), Dirac(20.0))
vaccine = MassVaccination(leaky_efficacy = 1.0, eligibility_time = 10.0)
campaign = Scheduled(vaccine; start_time = 10.0, end_time = 10.0)
model = ModelSpec(process; interventions = [campaign])
state = simulate(model; max_generations = 1, rng = Xoshiro(42))

(cases = state.cumulative_cases,
 doses = count(is_vaccinated, individuals(state)))
```

The result is one case and three doses: the index case remains infected despite
its dose, and both contacts are protected before their exposures on day 20. The
campaign ends on day 10, which stops new doses; the protection already given
lasts.

Now limit the campaign to one dose:

```@example action_delivery
limited = CapacityConstrained(campaign; budget_per_period = 1.0)
limited_model = ModelSpec(process; interventions = [limited])
limited_state = simulate(limited_model; max_generations = 1, rng = Xoshiro(42))

(cases = limited_state.cumulative_cases,
 doses = count(is_vaccinated, individuals(limited_state)))
```

This gives three cases and one dose. Population-wide actions are proposed
before the race starts. The index case is offered and claims the dose before
either contact, leaving both contacts unprotected.
`Scheduled(CapacityConstrained(vaccine; budget_per_period = 1.0);
start_time = 10.0, end_time = 10.0)` gives the same result, because both orders
check the proposed delivery date and count only doses that go ahead.

Capacity counts a dose against the budget of the day it is dated, not the
clock of the case that proposes it. Here the doses for the index case and
both contacts are all dated day 10, so they draw on the same budget whatever
day the index case was processed on; `period = 7.0` would charge the second
week, `[7, 14)`, not the first. The default `period = Inf` gives one budget
for the whole simulation.

### Proposing actions of your own

A clinic appointment can use the same scheduling and capacity limits. This
example offers each new contact an appointment on a fixed date and records
attendance only if the appointment goes ahead:

```@example clinic_action
using EpiBranch, Distributions, Random

struct ClinicAppointment <: EpiBranch.AbstractIntervention
    time::Float64
end

function record_attendance!(person, time, state)
    person.state[:attended] = true
    person.state[:appointment_time] = time
    return nothing
end

function EpiBranch.intervention_actions(visit::ClinicAppointment, state, candidates)
    [EpiBranch.InterventionAction(person, visit.time, record_attendance!)
     for person in candidates if !get(person.state, :attended, false)]
end

EpiBranch.capacity_key(::ClinicAppointment) = :attended
EpiBranch.capacity_time_key(::ClinicAppointment) = :appointment_time

appointments = CapacityConstrained(
    Scheduled(ClinicAppointment(10.0); start_time = 9.0, end_time = 11.0);
    budget_per_period = 1.0)
model = ModelSpec(BranchingProcess(Dirac(2), Dirac(20.0));
    interventions = [appointments])
state = simulate(model; max_generations = 1, rng = Xoshiro(42))

[person.state[:appointment_time] for person in individuals(state)
 if get(person.state, :attended, false)]
```

The output is `[10.0]`. Two appointments are proposed and the budget allows
one. `record_attendance!` records that the resource was used and when.
Attending has no effect on transmission, and all three people are infected here.

With the appointment on day 12 instead, nobody attends, because the schedule
ends on day 11. A proposal that `Scheduled` or `CapacityConstrained` turns down
is considered again only if the intervention proposes it again; nothing keeps
a queue of appointments. The rules for proposing, admitting and keeping effects
are in [Proposing, admitting and keeping actions](@ref).

## Custom clinical transitions

A case's own progression (testing, reporting, admission, treatment, recovery or
death) is described by clinical transitions, given as the `progression` of a
`ModelSpec`; the [Clinical transitions](transitions.md) tutorial covers the
built-in ones. A transition of your own subtypes
[`AbstractClinicalTransition`](@ref) and uses the same hooks as an
intervention, called once per case as it is settled: `initialise_individual!`
to set defaults, then `resolve_individual!` to work out what happens to the
case and when. A person who is never infected never has the transition's
values set, so code reading them uses `get` with a default.

### A milestone other transitions can use

Suppose a case is reported only after a positive test, and the reporting delay
counts from the test, not from onset. A `Testing` transition records
`:test_time`, and the built-in `Reporting` then starts from it with
`from = :test_time`. The incubation period is `LogNormal(1.5, 0.5)` and the
test follows onset after `LogNormal(0.5, 0.3)` days (mean and standard
deviation of the log):

```@example transitions_dev
using EpiBranch
using Distributions
using StableRNGs

clinical = clinical_presentation(incubation_period = LogNormal(1.5, 0.5))

struct Testing <: AbstractClinicalTransition
    delay::Distribution
    sensitivity::Float64
end

EpiBranch.required_fields(::Testing) = [:onset_time]

function EpiBranch.initialise_individual!(::Testing, ind, state)
    ind.state[:tested] = false
    ind.state[:test_time] = Inf
    return nothing
end

function EpiBranch.resolve_individual!(t::Testing, ind, state)
    ot = onset_time(ind)
    isnan(ot) && return nothing                        # no symptoms, no test
    rand(state.rng) < t.sensitivity || return nothing  # test misses the case
    ind.state[:tested] = true
    ind.state[:test_time] = ot + rand(state.rng, t.delay)
    return nothing
end

testing = Testing(LogNormal(0.5, 0.3), 0.9)
reporting_after_test = Reporting(delay = LogNormal(0.0, 0.2), from = :test_time)

model = ModelSpec(BranchingProcess(Poisson(2.0), Exponential(5.0));
    progression = [testing, reporting_after_test], attributes = clinical)
state = simulate(model; max_cases = 100, rng = StableRNG(42))

ind = individuals(state)[end]
(onset = onset_time(ind), tested = ind.state[:test_time],
 reported = ind.state[:reporting_time])
```

For a tested case the report follows the test, which follows onset. `Reporting`
skips a case whose `:test_time` is still `Inf` because it was never tested, in
the same way as it skips an asymptomatic case when timed from onset.
Transitions are worked out in the order of the `progression` list, so a
transition that reads another's values must come after it.

### Competing clinical outcomes

[`Death`](@ref) and [`Recovery`](@ref) end the case: they are terminal. Any
transition for which `is_terminal` returns `true`, and which has a
`terminal_event(t, ind)` method returning `(time, label)`, takes part. After
every transition is worked out, the earliest terminal event across the list
becomes the case's outcome, recorded as `:outcome` (the label) and
`:outcome_time`.

A third outcome, loss to follow-up, is another type with these methods.
`terminal_target` names the state it ends in, so EpiBranch can check that an
infectious period ends there (see [Terminal transitions and the end of
transmission](@ref)):

```@example transitions_dev
struct LostToFollowUp <: AbstractClinicalTransition
    delay::Distribution
    probability::Float64
end

EpiBranch.required_fields(::LostToFollowUp) = [:onset_time]
EpiBranch.is_terminal(::LostToFollowUp) = true
EpiBranch.terminal_target(::LostToFollowUp) = :lost

function EpiBranch.initialise_individual!(::LostToFollowUp, ind, state)
    ind.state[:lost_candidate_time] = Inf
    return nothing
end

function EpiBranch.resolve_individual!(t::LostToFollowUp, ind, state)
    ot = onset_time(ind)
    isnan(ot) && return nothing
    rand(state.rng) < t.probability || return nothing
    ind.state[:lost_candidate_time] = ot + rand(state.rng, t.delay)
    return nothing
end

function EpiBranch.terminal_event(::LostToFollowUp, ind)
    t = get(ind.state, :lost_candidate_time, Inf)
    return isfinite(t) ? (t, :lost) : nothing
end

progression = [
    Death(delay = LogNormal(2.5, 0.4), probability = 0.05),
    Recovery(delay = LogNormal(2.0, 0.4)),
    LostToFollowUp(LogNormal(1.5, 0.5), 0.1),
]
model = ModelSpec(BranchingProcess(Poisson(2.0), Exponential(5.0));
    progression = progression, attributes = clinical)
state = simulate(model; max_cases = 200, rng = StableRNG(42))

outcomes = [ind.state[:outcome] for ind in individuals(state) if haskey(ind.state, :outcome)]
(died = count(==(:died), outcomes), recovered = count(==(:recovered), outcomes),
 lost = count(==(:lost), outcomes))
```

Recovery has no probability, and most symptomatic cases recover. Loss
to follow-up, after about 4.5 days from onset (the median of
`LogNormal(1.5, 0.5)`), tends to come before recovery, about 7.4 days, and
death, about 12 days. The cases lost are mostly ones who would otherwise
have recovered. The same pattern works for admission to intensive care, or
outcomes that depend on treatment.

### A transition that does not end the case

A transition that is not terminal leaves out `is_terminal` and
`terminal_event`. It marks a point on the timeline that other transitions or
observation can read. Here reported cases are treated with an antiviral with
some probability:

```@example transitions_dev
struct AntiviralTreatment <: AbstractClinicalTransition
    delay::Distribution
    probability::Float64
end

EpiBranch.required_fields(::AntiviralTreatment) = [:onset_time]

function EpiBranch.initialise_individual!(::AntiviralTreatment, ind, state)
    ind.state[:treated] = false
    ind.state[:treatment_time] = Inf
    return nothing
end

function EpiBranch.resolve_individual!(t::AntiviralTreatment, ind, state)
    ot = onset_time(ind)
    isnan(ot) && return nothing
    get(ind.state, :reported, false) || return nothing   # only reported cases
    rand(state.rng) < t.probability || return nothing
    ind.state[:treated] = true
    ind.state[:treatment_time] = ot + rand(state.rng, t.delay)
    return nothing
end
```

A later `Death` transition can read `:treated` in its probability, so that
treated cases die less often:

```julia
Death(
    delay = LogNormal(2.5, 0.4),
    probability = (rng, ind) -> ind.state[:treated] ? 0.02 : 0.08,
)
```

To let [`progression_loglik`](@ref) evaluate the clinical timeline, the
transition needs a [`EpiBranch.transition_loglik`](@ref) method; without one,
`progression_loglik` stops with an error. It reads back the values
`resolve_individual!` wrote and returns `0.0` when the transition could not
have happened:

```@example transitions_dev
function EpiBranch.transition_loglik(t::AntiviralTreatment, ind)
    ot = onset_time(ind)
    isnan(ot) && return 0.0
    get(ind.state, :reported, false) || return 0.0
    treated = ind.state[:treated]
    time = treated ? ind.state[:treatment_time] : Inf
    occurred = treated && time <= outcome_time(ind)
    ll = EpiBranch.transition_term(
        t.probability, t.delay, ind, ot, occurred;
        censor = min(EpiBranch.infection_aborted_time(ind), outcome_time(ind))
    )
    occurred || return ll
    return ll + logpdf(t.delay, time - ot)
end

treated = ModelSpec(BranchingProcess(Poisson(2.0), Exponential(5.0));
    progression = [Reporting(delay = LogNormal(1.0, 0.3), probability = 0.7),
        AntiviralTreatment(LogNormal(0.5, 0.3), 0.6)],
    attributes = clinical)
treated_state = simulate(treated; max_cases = 200, rng = StableRNG(42))
progression_loglik(treated, treated_state)
```

[`EpiBranch.transition_term`](@ref) gives the term for whether the transition
happened. Reading `t.probability` directly would be wrong in two cases: a
probability built by [`exclusive_probabilities`](@ref), whose alternatives
share one random draw, and a case whose infection ended early, before the
transition could take effect. [The likelihood of a custom transition](@ref)
explains both.

A treatment drawn after the case has died did not happen. The
`censor` passed to `transition_term` above reads it that way, and the
transition says so on the case too with a
[`EpiBranch.censor_after_outcome!`](@ref) method, as the built-in
`Hospitalisation` does. The package calls it once the case's outcome is
known, but only when that outcome ends the clinical course
([`EpiBranch.ends_clinical_course`](@ref), `Death` by default):

```@example transitions_dev
function EpiBranch.censor_after_outcome!(::AntiviralTreatment, ind)
    if ind.state[:treatment_time] > outcome_time(ind)
        ind.state[:treated] = false
        ind.state[:treatment_time] = Inf
    end
    return nothing
end
```
