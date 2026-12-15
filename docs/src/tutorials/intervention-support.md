# Interventions with budgets and schedules

An intervention with a dose budget or a schedule behaves the same in every model that applies it.
This page describes a model by four components: the sharing of its budget, the timing of its schedule, the treatment of a person the budget turns away, and the groups it reads.
[`simulate`](@ref) on a model of individuals, such as [`BranchingProcess`](@ref), [`HomogeneousProcess`](@ref), [`MixingProcess`](@ref) or a network or household model, applies every intervention.
The count-level path of `simulate` ([Daily counts without individuals](count-simulation.md)) works on groups of people. It applies only the interventions listed under "Support in models of groups". A model with any other intervention runs as individuals.

## One budget, or one per group

A dose budget limits the reach of an intervention.
Given as a number or a schedule, `budget_per_period` is one pool shared by every group, in every model.
A [`PerGroup`](@ref) gives each group of the [`Population`](@ref) of the model its own budget, as a number or a schedule:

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

The groups are those of the population: the `groups` of a grouped population, or `1, 2, ...` when it names none.
A group of the population missing from the mapping is an error. An unknown name is also an error, so a mistyped name cannot pass as a scenario with no doses.
To give a group no doses, give it a budget of `0`.
A population with no groups has none to name. `PerGroup` raises an error there.
To split a budget by an attribute that the people carry instead, such as a district set by [`groups`](@ref), name it with `group_key`: `PerGroup(1 => 10.0, 2 => 20.0; group_key = :district)`. The attribute is read as [`GroupVaccination`](@ref) reads its `group_key`, so a budget per district works on every model, with or without a population. A campaign that doses a population from its type counts (a budgeted [`MassVaccination`](@ref), or the count-level path) reads only `group_key = :type`.
`PerGroup` also sets the places of a [`HeldCapacity`](@ref) per group. It works with every intervention with a budget, including one written outside the package.

## Schedule and refusal policy

A [`Scheduled`](@ref) with a `start_time` and `end_time` limits an intervention to a calendar window, in every model.
A `Scheduled` that starts after a number of infections (`start_after_cases` or an [`Infections`](@ref) trigger) is applied in every model, as it needs only the cumulative number of infections. One that waits on [`ReportedCases`](@ref), [`After`](@ref), another trigger or a predicate depends on individuals. A trigger written outside the package does too, unless it defines [`infection_threshold`](@ref). Only `simulate` on a model of individuals applies it.
By default `CapacityConstrained` drops a person the budget turns away (`on_refusal = DropRefused()`), in every model.
`on_refusal = DeferRefused()` books that person into a later period. Only `simulate` on a model of individuals does this.

## Support in models of groups

The count-level path applies a [`GroupVaccination`](@ref) or a [`MassVaccination`](@ref) with a dose budget, alone or under `Scheduled` (a `start_time`, `end_time` and number of infections only) and `CapacityConstrained` (one per campaign, with a shared or `PerGroup` budget and `on_refusal = DropRefused()`).
With a `coverage` below 1, only the people who accept receive doses. Refusals use none of the budget. For an input it cannot represent, such as a distribution as `leaky_efficacy` or `coverage`, a nonzero `dose_delay`, a `delay_to_immunity`, a `leaky_waning`, an `all_or_nothing_duration`, a `group_key` other than the type, `on_refusal = DeferRefused()`, more than one `CapacityConstrained` around a campaign, or a `Scheduled` that waits for anything but the clock or a count of infections, it names the input. The model then runs as individuals.
[`RingVaccination`](@ref), a [`MassVaccination`](@ref) without a dose budget, [`Isolation`](@ref), [`ContactTracing`](@ref), [`HeldCapacity`](@ref) and any other intervention need `simulate` on a model of individuals.

An intervention written outside the package is applied to groups by defining `EpiBranch.gives_group_doses` as `true` and the `EpiBranch.dose_*` facts of its dose; see its docstring.
Without it, it needs `simulate` on a model of individuals.

`test/test_engine_support.jl` runs every kind of model against this page.
If a model reads a different input, the test fails until the page is updated.
