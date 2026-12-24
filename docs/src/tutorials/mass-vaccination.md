# Mass and group vaccination

Can vaccinating the whole population, or whole groups, contain an outbreak, and what changes when doses are limited? This page covers [`MassVaccination`](@ref) with its rollout times and dose budgets, limits on how many people a ring, group or mass campaign reaches, and which models support them. For campaigns that visit a [`GroupVaccination`](@ref) group repeatedly, see [Dose schedules and refusal](dose-schedules.md).

It uses the outbreak model of [Isolation and contact tracing](interventions.md), with its `scenario` helper and its use of [`containment_probability`](@ref).

```@example vaccination
using EpiBranch
using Distributions
using StableRNGs

clinical = clinical_presentation(incubation_period = LogNormal(1.5, 0.5))

scenario(interventions = AbstractIntervention[], attributes = clinical) =
    ModelSpec(BranchingProcess(Poisson(3.0), Exponential(5.0)); interventions, attributes)

iso = Isolation(delay = Exponential(2.0), duration = Inf)
ct = ContactTracing(
    probability = 0.7, delay = Exponential(1.0),
    action = Quarantine(duration = Inf)
)
rv = RingVaccination(leaky_efficacy = 0.8)
nothing # hide
```

[`MassVaccination`](@ref) offers vaccine to the whole population: every index
case and every contact the outbreak generates, whether traced or not.
`eligibility_time` is the day a person can be vaccinated, and
protection starts `delay_to_immunity` days later; a person is protected
against an exposure only if both have passed by then. Here everyone becomes
eligible on day 30 and protection starts 14 days later:

```@example vaccination
mv = MassVaccination(leaky_efficacy = 0.85, eligibility_time = 30.0,
    delay_to_immunity = 14.0)

rng = StableRNG(42)
results = simulate(scenario(), 200; max_cases = 500, rng = rng)
println("No interventions: $(round(containment_probability(results).proportion, digits=3))")

rng = StableRNG(42)
results = simulate(scenario([mv]), 200; max_cases = 500, rng = rng)
println("Mass vaccination from day 30: $(round(containment_probability(results).proportion, digits=3))")
```

With R = 3, an outbreak that takes off reaches the case cap well before
protection starts on day 44. Containment stays level with the baseline
without interventions, at 0.04 for both. At 200 outbreaks the standard error
on each estimate is about 0.015.

For a gradual rollout in which each person becomes eligible at a random
time, pass a distribution. `Exponential(60.0)` makes the mean wait 60 days:

```@example vaccination
mv_random = MassVaccination(leaky_efficacy = 0.85,
    eligibility_time = Exponential(60.0),
    delay_to_immunity = 14.0)
nothing # hide
```

For a rollout by age, pass a function of the individual. This needs ages: add
[`demographics`](@ref) to the population characteristics. The rule
`ind.state[:age] >= 65 ? 30.0 : 90.0` reads "day 30 if aged 65 or over,
otherwise day 90":

```@example vaccination
mv_age = MassVaccination(
    leaky_efficacy = 0.85,
    eligibility_time = (rng, ind) -> ind.state[:age] >= 65 ? 30.0 : 90.0,
    delay_to_immunity = 14.0,
)

attrs = [clinical, demographics(age_distribution = Uniform(0, 90))]
rng = StableRNG(42)
results = simulate(scenario([mv_age], attrs), 200; max_cases = 500, rng = rng)
println("Age-stratified rollout: $(round(containment_probability(results).proportion, digits=3))")
```

Containment is at the no-intervention baseline again: the older group is
protected from day 44 and everyone else from day 104, and an outbreak that
takes off has reached the case cap well before either. The printed 0.055 and
the baseline 0.04 are two noisy estimates of the same quantity, as the
standard error above suggests; runs of 3,000 give 0.055 and 0.059, a gap of
under one standard error of the difference.

## Efficacy that varies between people

`leaky_efficacy` can be one number for everyone, a distribution (people differ at
random, with one draw per person, as for a varied immune response), or a
function of the individual such as one that depends on age. Here older people
respond less well:

```@example vaccination
mv_heterogeneous = MassVaccination(
    leaky_efficacy = (rng, ind) -> ind.state[:age] >= 65 ? 0.7 : 0.9,
    eligibility_time = (rng, ind) -> ind.state[:age] >= 65 ? 30.0 : 90.0,
    delay_to_immunity = 14.0,
)
nothing # hide
```

## A mass campaign with a dose budget

Wrapped in [`CapacityConstrained`](@ref), a `MassVaccination` gives a number of doses to the population instead of vaccinating each person on their `eligibility_time`.
Each dose goes to a person picked at random (the `dosing` rule, [`RandomDosing`](@ref) by default) and protects a susceptible it reaches with probability `all_or_nothing_efficacy * leaky_efficacy`.
[`SusceptibleDosing`](@ref) gives every dose to a susceptible. [`FavourVaccinated`](@ref)`(weight)` makes a person already protected `weight` times as likely as anyone else to receive each dose.
Those it protects leave the susceptibles, as infected people do.
A [`PerGroup`](@ref) budget gives one type of a model with several types its own doses.
This applies to a [`BranchingProcess`](@ref) with a [`Population`](@ref), on the individual-based and the count-level path; on the count-level path the doses of each day are given before that day's infections.

```julia
model = BranchingProcess(Poisson(4.0), DiscreteNonParametric([14], [1.0]);
    population = Population(100_000; immune = 10_000))
campaign = CapacityConstrained(MassVaccination(leaky_efficacy = 0.9, eligibility_time = 0.0);
    budget_per_period = Steps([14.0, 28.0], [0.0, 50_000.0, 0.0]), period = 14.0,
    unused_budget = ExpireUnused())
state = simulate(ModelSpec(model; interventions = [campaign]);
    n_initial = 100, max_time = 56.0, max_generations = 10_000)
```


## Limited vaccine supply

The scenarios above vaccinate everyone they reach. Real capacity is finite:
a fixed number of teams, a daily dose limit, a stockpile.
[`CapacityConstrained`](@ref) limits how many people a ring, group or mass
vaccination reaches: at most `budget_per_period` people every `period` days.
People beyond the limit are not vaccinated, and by default those traced first
are served first:

```@example vaccination
rv_capped = CapacityConstrained(rv; budget_per_period = 5.0, period = 1.0)

state_uncapped = simulate(scenario([iso, ct, rv]); condition = 50:200, max_cases = 200, rng = StableRNG(42))
state_capped = simulate(scenario([iso, ct, rv_capped]); condition = 50:200, max_cases = 200, rng = StableRNG(42))

println("Doses without a limit: $(count(is_vaccinated, individuals(state_uncapped)))")
println("Doses with at most 5 people admitted a day: $(count(is_vaccinated, individuals(state_capped)))")
```

The simulation offers the traced contacts of one case at a time, in the order it
settles cases, but checks each proposed dose against the allowance of the day
it is actually dated, whatever day the case making the trace was infected. A
dose for one day can be admitted before a case settled later asks for an
earlier day; the allowance for each day still holds across both.

[`capacity_usage`](@ref) reports how much of the allowance a simulated
outbreak had used, and how much was available, by the time it stopped:

```@example vaccination
capacity_usage(rv_capped, state_capped)
```

`priority` decides who is served when more people are waiting than the
allowance allows: it is a function of the individual and the simulation
state, and people with lower values are served first. The default orders by
trace time. A lottery among the people waiting:

```@example vaccination
rv_lottery = CapacityConstrained(rv; budget_per_period = 5.0, period = 1.0,
    priority = (ind, state) -> rand(state.rng))
nothing # hide
```

`period = Inf` (the default) makes the budget a single stockpile for the whole
outbreak:

```@example vaccination
rv_stockpile = CapacityConstrained(rv; budget_per_period = 200.0)
nothing # hide
```

With a finite `period`, `unused_budget = CarryOver()` (the default) adds a
day's unused allowance to the next day's; `unused_budget = ExpireUnused()`
discards it, so only that day's own `budget_per_period` is ever available. With
`CarryOver()` admissions can bunch: a quiet spell builds an allowance that a later day
spends at once, well above `budget_per_period` in a day.

To give each group its own budget, such as separate dose series for the under 5s and the over 5s, pass a [`PerGroup`](@ref) as `budget_per_period`. Its groups are those of the [`Population`](@ref) of the model. See [Interventions with budgets and schedules](@ref) for how every model reads it.

!!! note "Which models support capacity limits"
    On the network and household models, capacity limits work for group
    vaccination, ring vaccination and mass vaccination, with any
    `eligibility_window`: a dose the race withdraws for falling outside the
    window frees the capacity it used. To limit an intervention of your own,
    see [Capacity limits](@ref).

## Interventions with budgets and schedules

An intervention with a dose budget or a schedule behaves the same in every model that applies it. [`simulate`](@ref) on a model of individuals, such as [`BranchingProcess`](@ref), [`HomogeneousProcess`](@ref), [`MixingProcess`](@ref) or a network or household model, applies every intervention. The count-level path of `simulate` ([Daily counts without individuals](count-simulation.md)) works on groups of people and applies only the interventions marked "yes" below. For any other input the model runs as individuals, and the reason names the input.

| Input | Individual models | Count-level path |
|---|---|---|
| `budget_per_period` as a number or schedule | one pool shared by every group | yes |
| [`PerGroup`](@ref) budget | one budget per group of the [`Population`](@ref) | yes, with `group_key = :type` only |
| A `group_key` other than `:type`, such as `GroupVaccination(group_key = :age)` | yes | no |
| [`Scheduled`](@ref) with `start_time` and `end_time` | yes | yes |
| `Scheduled` after a number of infections (`start_after_cases` or an [`Infections`](@ref) trigger) | yes | yes |
| `Scheduled` waiting on [`ReportedCases`](@ref), [`After`](@ref), another trigger or a predicate | yes | no |
| A trigger written outside the package | yes | only if it defines [`infection_threshold`](@ref) |
| `on_refusal = DropRefused()` (default) | yes | yes |
| `on_refusal = DeferRefused()` | yes | no |
| `coverage` below 1 | yes | yes: refusals use none of the budget |
| A distribution as `leaky_efficacy` or `coverage`, a nonzero `dose_delay`, a `delay_to_immunity`, a `leaky_waning` or an `all_or_nothing_duration` | yes | no |
| More than one `CapacityConstrained` around a campaign | yes | no |
| [`GroupVaccination`](@ref) or a budgeted `MassVaccination`, alone or under `Scheduled` and `CapacityConstrained` | yes | yes |
| [`RingVaccination`](@ref), a `MassVaccination` without a budget, [`Isolation`](@ref), [`ContactTracing`](@ref) and [`HeldCapacity`](@ref) | yes | no |
| An intervention written outside the package | yes | only if `EpiBranch.gives_group_doses` is `true` and it defines the `EpiBranch.dose_*` facts of its dose |

A [`PerGroup`](@ref) gives each group of the `Population` of the model its own budget, as a number or a schedule:

```julia
doses = PerGroup(
    :under5 => 10.0,
    :over5 => Steps([7.0, 14.0], [0.0, 50.0, 0.0]),
)
campaign = CapacityConstrained(
    GroupVaccination(leaky_efficacy = 0.9, group_key = :age);
    budget_per_period = doses, period = 1.0
)
process = MixingProcess(
    population = Population([300, 700]; groups = ["under5", "over5"]),
    mixing_by = (:age,), mixing = FrequencyDependent([0.5 0.1; 0.1 0.5])
)
```

The groups are those of the population: the `groups` of a grouped population, or `1, 2, ...` when it names none. A group missing from the mapping is an error, and so is an unknown name. To give a group no doses, give it a budget of `0`. A population with no groups has none to name, so `PerGroup` raises an error there.

To split a budget by an attribute that the people carry instead, such as a district set by [`groups`](@ref), name it with `group_key`: `PerGroup(1 => 10.0, 2 => 20.0; group_key = :district)`. A campaign that doses a population from its type counts (a budgeted `MassVaccination`, or the count-level path) reads only `group_key = :type`. `PerGroup` also sets the places of a [`HeldCapacity`](@ref) per group, and works with every intervention with a budget, including one written outside the package.

`test/test_engine_support.jl` runs every kind of model against this page. If a model reads a different input, the test fails until the page is updated.
