# Scheduling and capacity limits

This page is for an intervention that starts on a date or a condition, is limited by a budget, or proposes actions for the schedule and the limits to admit. It assumes the [guide to writing an intervention](writing-interventions.md), and its examples use the `BorderClosure` from [Extending EpiBranch](@ref "A custom intervention: closing a border").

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
  neither the case count nor the number of reports already made can fall. The
  answer matters for fitting: a schedule that can close again gives up the
  isolation releases the likelihood would otherwise use.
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
An intervention with an action of known duration, such as `Isolation`, holds a
place for that long and reports it through `EpiBranch.held_for(iv, action)`
(and, for one that sets its effect directly in `resolve_individual!`, through
`EpiBranch.held_until(iv, individual)`). With the default
`hold = Inf` a place is kept until `release_capacity!(state, iv, person, at)`
gives it back; the `effect!` of an action can return a further action dated
when the stay ends that calls it. `held_usage(hc, state, at)` reports how many
places are held. A `PerGroup` capacity splits the places by group as it does for
`CapacityConstrained`.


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
