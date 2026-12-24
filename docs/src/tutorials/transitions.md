# Clinical transitions

Each case follows a disease timeline after infection: symptom onset, reporting, maybe admission to hospital, and recovery or death. You describe the timeline as a list of events called `progression` and give it to a [`ModelSpec`](@ref) alongside the transmission process. Control measures (isolation, contact tracing, vaccination) go in the model's `interventions`; the course of disease goes in its `progression`.

Each event takes its timing as either a `delay` or a `rate`. A `delay` is a fixed number of days or a distribution of days. A `rate` r gives an exponentially distributed waiting time with mean 1/r days, as in a compartmental model; only the general [`Transition`](@ref) event takes a `rate`.

## Built-in events

The package has five ready-made events. The first four are each timed from symptom onset by default:

- [`Reporting`](@ref): a symptomatic case is reported after a delay, with a probability that can be below 1.
- [`Hospitalisation`](@ref): a proportion of cases are admitted after a delay.
- [`Death`](@ref): a case dies after a delay, with a given probability.
- [`Recovery`](@ref): every symptomatic case gets a recovery time.
- [`Testing`](@ref): a sample is taken a delay after an event and read through an assay. It is covered in [Testing and classification](@ref).

Each event has its own delay distribution. `Death` and `Recovery` are final outcomes: each case ends with one of them (see [Competing outcomes](@ref) below). The example gives each case an incubation period, a reporting delay, a chance of admission, and a death or recovery:

```@example transitions
using EpiBranch
using Distributions
using StableRNGs

# incubation period, infection to onset: mean about 5 days
clinical = clinical_presentation(incubation_period = LogNormal(1.5, 0.5))

progression = [
    Reporting(delay = LogNormal(1.0, 0.3)),                          # onset to report
    Hospitalisation(delay = LogNormal(2.0, 0.5), probability = 0.2), # onset to admission
    Death(delay = LogNormal(2.5, 0.4), probability = 0.05),          # onset to death
    Recovery(delay = LogNormal(2.0, 0.4)),                           # onset to recovery
]

model = ModelSpec(
    BranchingProcess(Poisson(2.0), Exponential(5.0));  # R = 2, generation time mean 5 days
    progression = progression, attributes = clinical)

rng = StableRNG(42)
state = simulate(model; max_cases = 200, rng = rng)

cases = linelist(state)
first(cases[:, [:id, :date_infection, :date_onset, :date_reporting,
    :date_admission, :outcome, :date_outcome]], 5)
```

Each row of the line list is a case, with the date of each event it reached and its final outcome. `LogNormal(μ, σ)` takes the mean and standard deviation of the logarithm of the delay in days: `LogNormal(1.0, 0.3)` has a mean of about 2.8 days. `Exponential(θ)` has mean θ days.

### One case's timeline

The dates in one row are the events of a single case, in order from infection to outcome. This draws the first case that was reported, was admitted and then reached an outcome:

```@example transitions
using CairoMakie
using Dates

row = first(filter(r -> !ismissing(r.date_reporting) && !ismissing(r.date_admission) &&
    !ismissing(r.date_outcome) && r.date_admission < r.date_outcome, cases))
events = [("infection", row.date_infection), ("onset", row.date_onset),
    ("report", row.date_reporting), ("admission", row.date_admission),
    (row.outcome, row.date_outcome)]
days = [Dates.value(d - row.date_infection) for (_, d) in events]

fig = Figure(size = (640, 160))
ax = Axis(fig[1, 1]; xlabel = "Days since infection", yticksvisible = false,
    yticklabelsvisible = false, leftspinevisible = false, ygridvisible = false)
scatter!(ax, days, zeros(length(days)); markersize = 12)
text!(ax, days, [isodd(i) ? 0.15 : 0.5 for i in eachindex(days)]; text = first.(events), align = (:center, :bottom))
ylims!(ax, -0.2, 0.9)
xlims!(ax, -2, maximum(days) + 2)
fig
```


`Reporting` and `Hospitalisation` draw their own time independently of `Death` and `Recovery`, so a draw can fall after the case's outcome, as an admission after a recovery would. When the outcome ends the clinical course ([`ends_clinical_course`](@ref), true of `Death` only by default), the simulation resets such an event to "did not occur" (`:admitted` back to `false`, its time back to `Inf`). A recovery or a terminal `Transition` leaves later admissions standing, and no outcome cancels a report; see [`censor_after_outcome!`](@ref EpiBranch.censor_after_outcome!).

Where admission is meant to change the outcome, chain `Death` or `Recovery` onto `Hospitalisation` with `from = :admission_time`, so the outcome delay is measured from admission. A case not admitted never reaches `:admission_time`, so `Death` never enters its race and it recovers from onset as before:

```@example transitions
progression_post_admission = [
    Hospitalisation(delay = LogNormal(2.0, 0.5), probability = 0.2),
    Death(delay = LogNormal(1.5, 0.4), probability = 0.1, from = :admission_time),
    Recovery(delay = LogNormal(2.0, 0.4)),
]
model = ModelSpec(
    BranchingProcess(Poisson(2.0), Exponential(5.0));
    progression = progression_post_admission, attributes = clinical
)
state = simulate(model; max_cases = 200, rng = StableRNG(42))
```

## Asymptomatic cases

Only cases with a symptom onset go through events timed from onset. [`clinical_presentation`](@ref) makes a proportion of cases asymptomatic with `prob_asymptomatic`, for example `clinical_presentation(incubation_period = LogNormal(1.5, 0.5), prob_asymptomatic = 0.3)`, and these are skipped. The default of 0 gives every case an onset. [Asymptomatic cases and infectiousness](asymptomatic.md) covers how symptoms link to transmission.

## Probabilities and delays that depend on the person

`probability` and `delay` also accept a function of the random number generator and the person, `(rng, ind) -> value`. `ind.state[:age]` is the person's age, set by [`demographics`](@ref). `c ? a : b` is Julia for "if `c` then `a`, otherwise `b`", like `ifelse` in R.

```@example transitions
attrs = [
    clinical_presentation(incubation_period = LogNormal(1.5, 0.5)),
    demographics(age_distribution = Uniform(0, 90)),
]

# Probability of death among symptomatic cases: 30% for 80+, 2% otherwise.
death_age = Death(
    delay = LogNormal(2.5, 0.4),
    probability = (rng, ind) -> ind.state[:age] >= 80 ? 0.3 : 0.02,
)

progression = [death_age, Recovery(delay = LogNormal(2.0, 0.4))]
model = ModelSpec(BranchingProcess(Poisson(2.0), Exponential(5.0));
    progression = progression, attributes = attrs)

rng = StableRNG(42)
state = simulate(model; max_cases = 2000, rng = rng)

n_died = count(ind -> ind.state[:outcome] == :died, individuals(state))
n_died_80plus = count(individuals(state)) do ind
    ind.state[:outcome] == :died && ind.state[:age] >= 80
end
println("Deaths: $n_died, of which 80+: $n_died_80plus")
```

People aged 80 and over are about one in nine of the population here, but their probability of death is 15 times higher, so they make up most of the deaths. With so few deaths, the printed split varies between runs. Any characteristic you give people through `attributes` (risk group, comorbidity, vaccination status) can be used the same way, and so can the case's type in a [multi-type model](multi-type.md), `ind.state[:type]`.

## Events that depend on an earlier event

Some events happen only after another: only reported cases are admitted, for example. Make the probability of the later event 0 for everyone who has not had the earlier one, and list the events in the order they happen, because an event can only depend on events listed before it.

```@example transitions
# Only reported cases can be admitted; 20% of them are.
reported_hosp = Hospitalisation(
    delay = LogNormal(2.0, 0.5),
    probability = (rng, ind) -> get(ind.state, :reported, false) ? 0.2 : 0.0,
)

progression = [
    Reporting(delay = LogNormal(1.0, 0.3), probability = 0.5),
    reported_hosp,
]
model = ModelSpec(BranchingProcess(Poisson(2.0), Exponential(5.0));
    progression = progression, attributes = clinical)

rng = StableRNG(42)
state = simulate(model; max_cases = 200, rng = rng)

n_admitted = count(ind -> ind.state[:admitted], individuals(state))
n_admitted_unreported = count(ind -> ind.state[:admitted] && !ind.state[:reported],
    individuals(state))
println("Admitted: $n_admitted, of which not reported: $n_admitted_unreported")
```

No unreported case was admitted. `get(ind.state, :reported, false)` treats a case as not reported if the value is missing.

## Measuring delays from an earlier event

By default each built-in event is timed from symptom onset. The `from` argument times it from another event instead. The general [`Transition`](@ref) event takes the name of the event, `from` (by default infection), a `delay` or `rate`, a `probability`, and `terminal = true` for a final outcome. It records whether the case reached the event as `:name` and when as `:name_time`.

Here cases are tested a delay after onset, with probability 0.9, and reported a delay after the test:

```@example transitions
testing = Transition(:tested; from = :onset, delay = LogNormal(0.5, 0.3),
    probability = 0.9)
reporting_post_test = Reporting(delay = LogNormal(0.0, 0.2), from = :tested_time)

progression = [testing, reporting_post_test]
model = ModelSpec(BranchingProcess(Poisson(2.0), Exponential(5.0));
    progression = progression, attributes = clinical)

rng = StableRNG(42)
state = simulate(model; max_cases = 100, rng = rng)

first(linelist(state)[:, [:id, :date_onset, :tested, :date_tested, :date_reporting]], 5)
```

Cases without a test have no report. In each row, the test date follows onset and the report date follows the test.

!!! note "`from` accepts either the event or its recorded time"
    `Transition`, `Reporting`, `Hospitalisation`, `Death` and `Recovery` resolve `from` the same way: `from = :onset` and `from = :onset_time` both read `:onset_time`; `from = :infection` reads the case's infection time.

If you do not model symptom onset, time events from infection instead, and no `clinical_presentation` is needed. The built-in events take `from` as a function of the person:

```julia
Reporting(delay = LogNormal(2.0, 0.3), from = ind -> ind.infection_time)
```

`Transition(:reported; from = :infection, ...)` also times an event from infection, but it records `:reported_time`. The line list then has a `date_reported` column in place of `date_reporting`, and `weekly_incidence(state; by = TransitionCount(:reporting))` counts no cases. Use `Reporting` when you want the standard reporting dates.

## Competing outcomes

Death and recovery compete: each case ends with whichever final outcome happens first, the situation survival analysis calls competing risks. The outcome is recorded as `:outcome`, and its time as `:outcome_time`.

Next to a `Recovery`, the `probability` of `Death` is the probability that a case would die if it did not recover first. When recovery tends to come sooner than death, as in the example below, some of the cases that would have died recover first, and the proportion of cases dying is below the `probability` given. Here death comes a mean of about 13 days after onset and recovery about 8, so only about one in five cases drawn to die does so. With equal delays it is half of `probability`.

Further final outcomes join the competition through the general `Transition` with `terminal = true`. Here 10% of cases are lost to follow-up, a mean of about 5 days after onset, unless they die or recover first:

```@example transitions
progression = [
    Death(delay = LogNormal(2.5, 0.4), probability = 0.05),
    Recovery(delay = LogNormal(2.0, 0.4)),
    Transition(:lost; from = :onset, delay = LogNormal(1.5, 0.5),
        probability = 0.1, terminal = true),
]
model = ModelSpec(BranchingProcess(Poisson(2.0), Exponential(5.0));
    progression = progression, attributes = clinical)

rng = StableRNG(42)
state = simulate(model; max_cases = 2000, rng = rng)

outcomes = [ind.state[:outcome] for ind in individuals(state) if haskey(ind.state, :outcome)]
println("Outcome counts: ",
    (died = count(==(:died), outcomes),
     recovered = count(==(:recovered), outcomes),
     lost = count(==(:lost), outcomes)))
```

Most cases recover. The deaths and losses to follow-up, 16 and 157 of 2,000 cases, are fewer than 5% and 10% of cases, because recovery often comes first.

### An exact case fatality ratio

To fix the proportion of symptomatic cases who die, the outcomes must be mutually exclusive. If death and recovery each happened independently, with probabilities 0.05 and 0.95, some cases would get both and some neither. [`exclusive_probabilities`](@ref) makes each case have exactly one of them, with the probabilities given. `Recovery` always happens and has no probability to set, so the recovery outcome is a general `Transition` with its own probability:

```@example transitions
death_p, recovered_p = exclusive_probabilities([0.05, 0.95])
exact_cfr = [
    Death(delay = LogNormal(2.5, 0.4), probability = death_p),
    Transition(:recovered, from = :onset, delay = LogNormal(2.0, 0.4),
        probability = recovered_p, terminal = true),
]
model = ModelSpec(BranchingProcess(Poisson(2.0), Exponential(5.0));
    progression = exact_cfr, attributes = clinical)

rng = StableRNG(42)
state = simulate(model; max_cases = 300, rng = rng)
symptomatic = [ind for ind in individuals(state) if !isnan(onset_time(ind))]
n_missing = count(ind -> !haskey(ind.state, :outcome), symptomatic)
n_died = count(ind -> get(ind.state, :outcome, nothing) == :died, symptomatic)
println("Symptomatic cases: ", length(symptomatic), ", missing an outcome: ", n_missing)
println("Died: ", n_died, " of ", length(symptomatic))
```

Every symptomatic case has an outcome. The proportion who died is close to 5%, with the difference due to chance. `ModelSpec` warns when every final outcome has a fixed `probability` below 1, because some cases could then end without an outcome; probabilities from `exclusive_probabilities` do not trigger the warning.

## Likelihood of the clinical timeline

To fit reporting or outcome delays to observed cases, you need the likelihood of each case's timeline. [`progression_loglik`](@ref) gives the log-likelihood of the simulated cases' timelines under the `progression`: for each event, the probability that it did or did not happen and, when it happened, the probability density of its delay.

```@example transitions
progression = [
    Reporting(delay = LogNormal(1.0, 0.3), probability = 0.7),
    Recovery(delay = LogNormal(2.0, 0.4)),
]
model = ModelSpec(BranchingProcess(Poisson(2.0), Exponential(5.0));
    progression = progression, attributes = clinical)

rng = StableRNG(42)
state = simulate(model; max_cases = 200, rng = rng)
progression_loglik(model, state)
```

Higher values fit the timelines better. [`pairwise_surv_loglik`](@ref) gives the likelihood of who was infected and when; the two added together are the log-likelihood of the whole outbreak. Cases that never reached the event an event is timed from (an asymptomatic case for an event timed from onset) contribute nothing.

!!! warning "Delays that depend on the person cannot be evaluated"
    A delay given as a function `(rng, ind) -> ...` can be simulated but has no density, and `progression_loglik` throws an error on it. To use the likelihood, give each delay as a distribution or a fixed number of days.

To write your own kind of event, see [Custom clinical transitions](@ref), and [The likelihood of a custom transition](@ref) for its likelihood.
