# Writing an intervention

This page is for a control measure the package does not include: a treatment that ends infections early, a rule for whose contacts are traced, a measure that blocks some transmissions. An intervention is a `struct` that subtypes `AbstractIntervention`, with a method for each step of the simulation it acts at. A step it leaves out leaves the simulation unchanged. The page builds on the border closure in [Extending EpiBranch](extending.md), which used a single method, and the [words used in these pages](@ref "Words used in these pages") are defined there.

## A worked example

Each person wears a mask with some probability, and a masked case blocks a share of its transmissions. Two methods do it: `initialise_individual!` decides, once for each person, whether they wear a mask, and `competing_risk` returns a [`Risk`](@ref) for each infector and contact:

```@example guide_masks
using EpiBranch
using Distributions
using StableRNGs

struct Masks <: AbstractIntervention
    uptake::Float64
    block_probability::Float64
end

function EpiBranch.initialise_individual!(m::Masks, individual, state)
    individual.state[:masked] = rand(state.rng) < m.uptake
    return nothing
end

function EpiBranch.competing_risk(m::Masks, parent, contact, state)
    parent.state[:masked] || return nothing
    return Risk(event_time = 0.0, block_probability = m.block_probability)
end

process = BranchingProcess(NegBin(2.5, 0.16), Exponential(5.0))
baseline = simulate(ModelSpec(process), 500; max_cases = 500, rng = StableRNG(1))
masked = simulate(ModelSpec(process; interventions = [Masks(0.8, 0.6)]), 500;
    max_cases = 500, rng = StableRNG(1))
(baseline = containment_probability(baseline).proportion,
 masked = containment_probability(masked).proportion)
```

`Risk(event_time = t, block_probability = p)` blocks a transmission at or after time `t` with probability `p`. A risk may also take a `release_time` that ends the block, for a removal such as quarantine. Return `nothing` for a pair the intervention does not affect, or a tuple of risks when it acts in more than one way. A contact is infected only if no risk blocks it. A measure that changes *how many* people a case infects, such as a cap on gathering size, belongs in the offspring distribution instead (see [Change how many people each case infects](@ref)).

## The hooks most interventions need

A hook is a package function the simulation calls at a fixed step. Every built-in model settles one case at a time, in order of infection time, and calls the hooks in the order below:

| Hook | Called | You write it to |
|---|---|---|
| `initialise_individual!(iv, individual, state)` | Once, when each person is created | Set the values the intervention keeps on each person, such as `:masked`. |
| `resolve_individual!(iv, individual, state)` | Once per infected case, before it infects anyone | Work out what happens to the case and when, as `Isolation` does from the onset time. |
| `trace_contacts!(iv, state, infector, contacts)` | Once per case, before its contacts are known to be infected | Act on the contacts the case reached, as contact tracing does. |
| `intervention_actions(iv, state, candidates)` | Once per case, after every intervention's `trace_contacts!` | Propose actions on other people, such as doses, for the schedule and capacity limits to admit. |
| `competing_risk(iv, parent, contact, state)` | For each infector–contact pair, when the simulation reaches that potential infection | Return a [`Risk`](@ref) that can block the transmission. |

[Intervention hooks](intervention-hooks.md) lists every other hook and trait, the order of the steps with a diagram, and what each model calls. Interventions apply in the order they appear in `interventions = [...]`, and each sees what earlier ones wrote for the same case.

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

A person's own susceptibility and an infector's infectiousness are handled the same way as an intervention: as risks that can block a transmission. `competing_risk` is the single way to block one, whether the reason is a vaccine, a border closure or the person's own susceptibility. Six built-in risks are always present:

- [`EpiBranch.HostSusceptibility`](@ref) blocks with probability `1 - susceptibility` of the contact.
- [`EpiBranch.InfectorInfectiousness`](@ref) blocks with probability `1 - infectiousness` of the infector.
- [`EpiBranch.InfectiousSource`](@ref) blocks every transmission from someone who is not infected. It has nothing to block on the built-in models, since only infected people make exposures (see [Following up contacts who were not infected](@ref)).
- The end of an infectiousness window blocks a contact timed at or after the earliest `until` state of the infector's window, such as their death or recovery (see [Infectiousness windows](@ref)). A window with no `until` blocks nothing.
- [`EpiBranch.AbortedInfection`](@ref) blocks every transmission an infector makes from its `:infection_aborted_time`, so an infection ended by [`EpiBranch.abort_infection!`](@ref) stays ended after the intervention that ended it stops being active.
- [`EpiBranch.HostImmunity`](@ref) blocks every exposure of a contact who has already been infected, until [`susceptible_again_time`](@ref) is in the past. A model whose `progression` reaches `:susceptible_again` records a new, separate infection episode (see [Individual state and reserved keys](@ref)).

A susceptibility or infectiousness of `1.0` blocks nothing, and these risks have no effect unless a population characteristic sets a value below one. They always apply, so a risk of your own should not apply susceptibility or infectiousness a second time. `HostSusceptibility` and `InfectorInfectiousness` apply contact by contact on branching processes and on models written against `contacts_of`. The other fixed-population models apply the same two values as multipliers on the rate of transmission instead (see [Continuous-time models: further details](@ref)). A risk of your own applies on every model.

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

## Requiring values on each person

If your intervention depends on values set by a population characteristic
(such as `:onset_time`), declare them with `EpiBranch.required_fields`, and the
simulation stops with a clear error at the start when they are missing:

```julia
EpiBranch.required_fields(::MyIntervention) = [:onset_time, :asymptomatic]
```


## Where next

- [Intervention hooks](intervention-hooks.md): every hook and trait, and the order of the steps.
- [Scheduling and capacity limits](scheduling-and-capacity.md): start an intervention on a date or a condition, limit it by a budget, or propose actions for them to admit.
- [Custom vaccination](custom-vaccination.md): a vaccination of your own, or a vaccine effect that does not fit the built-in parameters.
- [Custom clinical transitions](custom-transitions.md): testing, treatment or loss to follow-up as events of the case's own progression.
