# Proposing, admitting and keeping actions

This page gives the rules behind [Intervention actions](@ref): what an intervention returns, when an action is admitted, and what is kept when the same action is proposed again.

## Proposing and effects

An intervention defines `EpiBranch.intervention_actions(iv, state, candidates)` and returns `EpiBranch.InterventionAction(individual, time, effect!)` values. It may add people beyond `candidates`, as group vaccination does. Every model calls it once each case settles, with the people `EpiBranch.action_candidates` chooses: by default the case and the contacts it can still reach. An intervention that chooses its own candidates writes a method of `action_candidates`.

- **`effect!(individual, time, state)`** runs when an admitted action's `time` arrives, against the state as it then stands: at once outside a continuous-time race, on the race's event queue within one.
- **A returned vector of actions** is admitted through the same funnel, so an effect can schedule what follows from it, such as a follow-up visit.
- **`claim!`** is a second callable, `InterventionAction(individual, time, effect!; claim! = nothing)`, run once at admission for bookkeeping a later proposal needs straight away. Ring and group vaccination record the dose there.
- **A proposal must not record anything.** Only an admitted action may.

## Schedules and capacity

`Scheduled` checks the proposed action time. A condition function sees it as `state.max_infection_time`, with the current case count and generation. `CapacityConstrained` checks the same time against the budget of the period it falls in.

- **A resource of your own** needs `capacity_key` and `capacity_time_key`, and the flag is set only after successful delivery. An action on a person who already has the flag passes the check without another charge.
- **A budget per group** needs no method: `PerGroup` as `budget_per_period` (or as the `capacity` of `HeldCapacity`) gives each group its own budget, with the same `period` and `unused_budget`.
- **Uses outside an admitted action**, such as a tracer of your own applying a `TraceAction`, are reported with `EpiBranch.record_capacity_use!(action, person, state)` once the flag is set. `record_dose!` and the built-in tracers report themselves.
- **`Isolation`** writes its effect in `resolve_individual!`, so a `CapacityConstrained` wrapping it checks the budget right after that hook, through `intervention_time` and `reset!`.
- **`ContactTracing`** records who was reached in `trace_contacts!`, then proposes the follow-up as an action dated at the trace time. `Quarantine` defines `capacity_key` and `capacity_time_key` on its `TraceAction`; `FlagOnly` and `RecordOnly` remove nobody and do not. A trace at `Inf` applies directly.
- **Group counts.** A model of counts or compartments applies an intervention only if `EpiBranch.gives_group_doses(iv)` is `true`. Its dose is described by `EpiBranch.dose_group_key` and `EpiBranch.dose_efficacy` (no default), and `EpiBranch.dose_coverage`, `EpiBranch.dose_delay`, `EpiBranch.dose_delay_to_immunity` and `EpiBranch.dose_waning` (default: a leaky dose in full at the trigger, with no delay and no waning). See [Interventions with budgets and schedules](@ref).

Protection follows its effect date even after the delivery schedule ends. Vaccination declares this with `EpiBranch.persistent_competing_risks(iv) = true`, which an intervention of your own can use when its `competing_risk` reads recorded effects. The default is `false`, and `Scheduled` and `CapacityConstrained` pass the declaration on.

## Keeping draws

`EpiBranch.action_draw!(sample, individual, key)` keeps a delay or acceptance draw when the same action is proposed again. Distinct visits need distinct keys.

```@example cached_visit
using EpiBranch, Distributions, Random

person = Individual(id = 1)
rng = Xoshiro(42)
draw_time() = rand(rng, Uniform(9.0, 11.0))
first_time = EpiBranch.action_draw!(draw_time, person, :clinic_visit)
next_time = EpiBranch.action_draw!(draw_time, person, :clinic_visit)
first_time == next_time
```

The result is `true`: the second call uses the stored draw.

A refused admission may be considered again when proposed again, but is not queued. An earlier trigger can bring forward an action not yet admitted. Admission fixes the recorded date and effect draws, and later triggers do not change them, except for a group dose to a person whose infection is not yet final (see below).

An effect can return a further action. This example reminds each person on day 10 and, when the reminder goes ahead, proposes a follow-up seven days later:

```@example follow_up
using EpiBranch, Distributions, Random

struct Reminder <: EpiBranch.AbstractIntervention
    time::Float64
end

function follow_up!(person, time, state)
    person.state[:followed_up_at] = time
    return nothing
end

function remind!(person, time, state)
    person.state[:reminded_at] = time
    return [EpiBranch.InterventionAction(person, time + 7.0, follow_up!)]
end

function EpiBranch.intervention_actions(r::Reminder, state, candidates)
    [EpiBranch.InterventionAction(person, r.time, remind!)
     for person in candidates if !haskey(person.state, :reminded_at)]
end

model = ModelSpec(BranchingProcess(Dirac(2), Dirac(20.0));
    interventions = [Reminder(10.0)])
state = simulate(model; max_generations = 1, rng = Xoshiro(42))

[(person.state[:reminded_at], person.state[:followed_up_at])
 for person in individuals(state)]
```

Each of the three people is reminded on day 10 and followed up on day 17.

## When actions run

By default actions run after a newly final case is traced, are offered to the people `action_candidates` chooses, and must work without the infection time of a contact whose infection is not yet final. That needs a model that names contacts (`EpiBranch.supplies_contacts(model) = true`), unless the intervention declares `EpiBranch.needs_contacts(iv) = false`, as group delivery does. Ring delivery, which does need contacts, supports an eligibility window with no end, and an intervention that needs contacts is not offered to a model with its own simulation loop that names none.

`EpiBranch.acts_on_population(iv) = true` opts in to the other way: actions run once, before any case settles, for every member and for each contact a branching process creates. Mass vaccination declares this. Scheduling and capacity work the same either way. On a household model a capacity limit puts every household on one clock, so a finite `period` is counted in calendar order across households.

On continuous-time models, admission affects people whose infection is not yet final and the current case. Earlier cases are not revised, an action dated before the current simulation time has expired and is skipped, and selection and delay functions may use only what is known when the action is proposed. Protection still uses the risks at the time of each proposal and the recorded delivery and immunity dates. Dose prerequisites are checked against the proposed date before admission.

## Revising doses

Cases become final in order of infection, not in order of eligibility, so a case can be found eligible before the case that infected it: a secondary case confirmed by a laboratory before its infector, or the first case in a group that is never confirmed. A later search can then find an earlier trigger, and `may_revise` lets the dose follow it.

A group or ring dose for a person whose infection is not yet final moves earlier when a later search finds an earlier trigger. The dose of a person whose infection is final, and a dose another vaccination gave, keep their date.

- **`EpiBranch.may_revise(iv, prior_trigger, new_trigger)`** says whether a dose admitted under `prior_trigger` may move to `new_trigger`. The default is `false`; group and ring vaccination allow a genuine improvement.
- **`EpiBranch.revisable_dose_action(v, ind, trigger, time)`** records a first dose and moves an existing one, following `EpiBranch.may_move_dose(v, recorded_time, new_time)`. That is `true` by default; group and ring vaccination move a dose only earlier.
- **`EpiBranch.is_settled(state, ind)`** is `true` once a continuous-time model has finished its own round of proposals for `ind`, and `false` for a person whose infection is not yet final (and for the case being made final, during its own round). A trace that reaches a settled person later is passed on through `EpiBranch.on_late_trace!`. That hook can still change what an intervention did to them.
