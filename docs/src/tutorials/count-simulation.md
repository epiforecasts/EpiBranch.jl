# Simulating daily counts without individuals

A branching process in which nothing about a person feeds back on transmission does not need each person simulated to give the right daily counts. [`simulate`](@ref) runs such a model on a count-level path: it draws the number of people infected on each day from the cohorts of earlier days, at a cost that grows with the number of days, whatever the number of cases (an offspring law other than `Poisson` or `NegBin` is the exception, see below). The result is a [`CountSimulationState`](@ref), which builds the people, and so the line list, only when they are asked for. The step is the time unit of the model, whether days, weeks, months or years. Every delay is counted in these steps, and the examples below are written in days.

## Conditions for count-level runs

The model must have a generation time that is a discrete distribution on whole time steps, starting at step 1 and ending at a largest value. Nothing about individuals may act on transmission, apart from the vaccination campaigns described below. The population is unlimited or finite: a finite one is depleted day by day, type by type. A model with several types qualifies when it has a population with a size for each type (`Population(sizes)`); a single `Population(size)` shared by several types runs as individuals. The offspring law is a `Poisson`, a negative binomial (`NegBin`), a [`PoissonLognormal`](@ref) or [`PoissonWeibull`](@ref), or a [`RenewalOffspring`](@ref) with a vector generation time. A negative binomial cohort needs one gamma draw for its total infectiousness. A Poisson lognormal or Poisson Weibull cohort needs one draw for each member, and the state keeps these draws to share out the infections of the cohort when the people are built. A model with one window also qualifies with any other discrete offspring law on the non-negative integers, such as `Binomial` or `Geometric`, in an unlimited or a finite population and with one type or several. Each member keeps its own offspring count, and the generation time sets the day on which each offspring falls. For these laws and for the two Poisson mixtures above the time and memory grow with the number of cases as well as the number of days. The offspring laws of all types in a model with several types must be of one kind: Poisson mixtures or counted laws. A process with several [`Infectiousness`](@ref) windows qualifies when each starts at infection, has no `until` or `calendar`, and meets the conditions above, with Poisson-mixture laws only: each case then draws its infectiousness for each window independently. A multi-type process built from a next-generation matrix ([`BranchingProcess`](@ref)`(M, dist_fn, generation_time)`) qualifies too. `index_types` sets the types of the index cases as in the individual simulation, and each infector draws its total infectiousness from the law that `dist_fn` gives for its type. A [`ModelSpec`](@ref) adding `attributes`, `progression` and `observation` also qualifies, because these are drawn for each case once it exists and leave the transmission tree unchanged, provided every delay in them (the incubation period of [`clinical_presentation`](@ref) and the `delay` or `rate` of each progression step) is discrete on whole time steps. A continuous delay runs as individuals.

The run must be asked for in a way counts can answer: a finite `max_time` or a `max_cases`, with `max_generations` set to `nothing` or to a value other than its default, no `stopping_rules`, `condition` or `initial_cases`, and no [`CommonRandomNumbers`](@ref). A run with `max_cases` ends at the end of the first day on which the total reaches it, and can hold more cases than that. A `max_generations` is applied exactly by tracking each day's cohort by generation, at a cost that grows with its value. A run with the default `max_generations`, or any other run not described here, is an individual simulation. [`containment_probability`](@ref)`(model, n; max_cases)` runs on counts for a model that qualifies, with the default `max_generations` applied.

`simulate(model, n)` takes the same keywords and returns a vector of `n` count-level runs. `containment_probability(model, n)` and the vector methods of `containment_probability` read the `extinct` flag of each run. A run is contained when transmission has died out by `max_time`.

## A finite population and vaccination

A finite population runs on counts as described above. `state.susceptibles` holds the number of susceptibles left in each type after subtracting prior immunity and initial cases. Each day's contacts are allocated at random among the people of each type, so each susceptible is reached with probability `1 - exp(-contacts / size)`, as when each contact is decided in turn. Infections are shared among the cohorts in proportion to the contacts each made. The cost does not depend on the number of cases.

A [`ModelSpec`](@ref) with `GroupVaccination` (with `group_key = :type`) or a budgeted [`MassVaccination`](@ref) under [`CapacityConstrained`](@ref), and optionally `Scheduled` with a `start_time`, an `end_time` and a number of infections to wait for (`start_after_cases` or an [`Infections`](@ref) trigger), qualifies when the population is finite. The doses of the day interval `[t - 1, t)` reach the susceptibles before the contacts of day `t` are drawn. A `MassVaccination` gives them by its `dosing` rule, as in the individual simulation. A dose of a `GroupVaccination` reaches a susceptible of a type with probability equal to their share of the population of the type and protects with probability `all_or_nothing_efficacy * leaky_efficacy`. A `coverage` below 1 thins the doses: each is taken up with that probability. A schedule that waits for infections opens on the day the counts reach that number. This approximates the individual simulation, which offers doses to contacts as they are made, but the two agree only when the budget reaches everyone. A specification this cannot apply runs as individuals.

```@example count_simulation
using EpiBranch, Distributions, StableRNGs, DataFrames, Statistics

generation_time = DiscreteNonParametric(1:4, [0.1, 0.4, 0.3, 0.2])
sized = BranchingProcess(NegBin(2.0, 0.5), generation_time; population = Population(5000))
campaign = CapacityConstrained(
    GroupVaccination(leaky_efficacy = 0.9, group_key = :type);
    budget_per_period = 100.0, period = 1.0
)
vaccinated = simulate(
    ModelSpec(sized; interventions = [campaign]); n_initial = 10, max_time = 60,
    max_cases = nothing, max_generations = nothing, rng = StableRNG(3)
)
(cases = vaccinated.cumulative_cases, susceptibles = only(vaccinated.susceptibles))
```

## Discretising a continuous generation time

A generation time measured in continuous time becomes a discrete one by double interval censoring: the infector's infection time is uniform within its step, and the infectee's is recorded as a whole step. With CensoredDistributions.jl loaded, `double_interval_censored` gives this distribution. Drop the mass on day 0 and renormalise, because a count-level step moves forward by at least one step, then put the probabilities on the lags with `DiscreteNonParametric`:

```julia
using EpiBranch, Distributions, CensoredDistributions

continuous = Gamma(4.0, 1.2)
# interval = 1 is one time step, here one day
censored = double_interval_censored(continuous; interval = 1, upper = 15)
weights = [pdf(censored, lag) for lag in 1:15]
generation_time = DiscreteNonParametric(1:15, weights ./ sum(weights))
```

The individual simulation of a model with this generation time runs the same discrete model as the count-level path, which allows the two to be compared.

```@example count_simulation
model = BranchingProcess(NegBin(1.3, 0.5), generation_time)

state = simulate(
    model; n_initial = 10, max_time = 30, max_cases = nothing,
    max_generations = nothing, rng = StableRNG(1)
)
```

The state holds the count for each day, and the people are built when a table asks for them. The same seed gives the same line list however many times it is asked for.

```@example count_simulation
state.counts[1:10]
```

```@example count_simulation
first(linelist(state), 5)
```

## Discretising the other delays

The incubation period, the reporting delay and any other progression delay must be on whole time steps. Discretise each as the generation time above, keeping the mass on step 0:

```julia
function discretise(delay, upper)
    censored = double_interval_censored(delay; interval = 1, upper)
    weights = [pdf(censored, day) for day in 0:(upper - 1)]
    return DiscreteNonParametric(0:(upper - 1), weights ./ sum(weights))
end

incubation = discretise(LogNormal(1.5, 0.4), 15)
reporting = discretise(Gamma(2.0, 1.5), 11)
spec = ModelSpec(
    BranchingProcess(NegBin(1.3, 0.5), generation_time);
    attributes = clinical_presentation(incubation_period = incubation),
    progression = [Reporting(delay = reporting)]
)
```

The result approximates the continuous model. Check the counts against the individual path, which takes continuous delays as they are.

## Continuing a run

`simulate(model, state; max_time)` continues the run. Each cohort keeps the infectiousness it was drawn with, so continuing gives the same result as running to the later time in one go.

```@example count_simulation
simulate(model, state; max_time = 40)
state
```

## Continuing with given infections

To follow a recorded course, [`continue_with_infections!`](@ref) takes the number infected in each type on each day in place of the Poisson draw, and returns the level of transmission each count implies: the count over the mean number the model has due. The infections are shared among the cohorts as they would be given that count, whatever the level, so the draw needs no weight, and the counts of one type do not change the draw for another. Days go in order, so an infection on the second day of a step can come from one on the first. A step of one day therefore has no infections caused within it. The model must have a Poisson-mixture offspring law, not an [`EpiBranch.OffspringCountRule`](@ref).

```julia
# Type rows, day columns: 30, 25 and 20 people on the next three days.
levels = continue_with_infections!(model, state, [30 25 20])
```

## A time-varying reproduction number

A [`RenewalOffspring`](@ref) with a vector generation time also qualifies, with `R(t)` read at the day of each infection:

```@example count_simulation
R(t) = t < 15 ? 1.4 : 0.8
renewal = BranchingProcess(Infectiousness(RenewalOffspring(R, [0.2, 0.5, 0.3]; k = 1.0)))
simulate(
    renewal; n_initial = 10, max_time = 40, max_cases = nothing,
    max_generations = nothing, rng = StableRNG(2)
)
```

The continuous form of `RenewalOffspring`, which thins contacts against `R_max`, does not qualify, because its generation time is not discrete on the day.

## A state to continue and copy

A [`CountSimulationState`](@ref) keeps the cohort of every day, so that the people can be built from it. A run that only continues, such as a particle filter that copies one state for each particle at each observation, needs the cohorts inside the support of the generation time and the susceptibles. [`EpiBranch.compact`](@ref) gives a copy that keeps only those. Continuing it with `simulate(model, state; max_time)` drops each cohort as it leaves the support, and a copy no longer includes the cohort of every earlier day. The counts, extinction and the susceptibles are those of the full state, but the people cannot be built from a compact state, so `individuals` and the tables raise an error.

```@example count_simulation
full = simulate(
    model; n_initial = 10, max_time = 30, max_cases = nothing,
    max_generations = nothing, rng = StableRNG(1)
)
light = EpiBranch.compact(full)
simulate(model, light; max_time = 40, rng = StableRNG(2))
(days = light.day, cohorts_kept = length(light.generation_counts), cases = light.cumulative_cases)
```
