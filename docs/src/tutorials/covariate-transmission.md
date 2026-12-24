# Covariates and time-varying transmission

This page covers network and household models, where transmission between each pair of people can depend on who they are, on the calendar date, or on events during the outbreak, in simulation and in the pairwise likelihood used for fitting.
For a branching process, where a reproduction number that changes over time is a function in place of the offspring distribution, see [Change how many people each case infects](@ref).

## An effect on a 1,000-person outbreak

The simulation below spreads an outbreak over a small-world network of 1,000 people.
A quarter of them have a covariate `high_contact`, which doubles the rate at which they are infected.
A policy on day 14 cuts the rate of infectious contact to a quarter.
Each scenario is simulated 50 times, from 5 index cases.

```@example effect
using EpiBranch, Distributions, StableRNGs, Graphs, DataFrames, Statistics

network = watts_strogatz(1000, 8, 0.1; rng = StableRNG(1))
progression = [Transition(:infectious; delay = 1.0),
    Transition(:recovered; from = :infectious, delay = 5.0, terminal = true)]
high_contact = [person % 4 == 0 for person in 1:1000]
rate = 1 / 14   # infectious contacts per day along each link

function outbreak_model(calendar)
    # The distribution has a rate of 1 per day; the calendar scales it.
    kernel = PairKernel(
        context -> Exponential(high_contact[context.susceptible] ? 0.5 : 1.0);
        calendar)
    return ModelSpec(NetworkProcess(network, kernel); progression)
end

no_policy = outbreak_model(Steps([14.0], [rate, rate]))
with_policy = outbreak_model(Steps([14.0], [rate, rate / 4]))
runs_none = simulate(no_policy, 50; n_initial = 5, rng = StableRNG(2))
runs_policy = simulate(with_policy, 50; n_initial = 5, rng = StableRNG(2))
```

The table gives the mean outbreak size and the share of each group infected:

```@example effect
# People are numbered by their position in the network, so `ind.id` is the node.
infected(state) = [ind.id for ind in individuals(state) if ind.id > 0]
share(runs, group) = mean(count(i -> high_contact[i] == group, infected(s)) for s in runs) /
                     count(==(group), high_contact)

DataFrame(
    scenario = ["no policy", "policy on day 14"],
    cases = [mean(s.cumulative_cases for s in runs_none),
        mean(s.cumulative_cases for s in runs_policy)],
    high_contact_infected = [share(runs_none, true), share(runs_policy, true)],
    others_infected = [share(runs_none, false), share(runs_policy, false)])
```

Without the policy nearly everyone is infected, and the covariate shows as a higher share among the high-contact group.
With the policy, the outbreak is about a fifth of the size, and the gap between the groups is larger in relative terms.

The weekly cases show when the policy bites:

```@example effect
using CairoMakie

fig = Figure(size = (600, 300))
ax = Axis(fig[1, 1]; xlabel = "Week", ylabel = "Mean cases per week")
for (runs, label) in ((runs_none, "no policy"), (runs_policy, "policy on day 14"))
    weekly = combine(groupby(incidence(runs; interval = 7), :date), :cases => mean => :cases)
    lines!(ax, 1:nrow(weekly), weekly.cases; label)
end
axislegend(ax)
fig
```

The rest of the page explains each part of this model and how the same rule gives the likelihood.

## Contact intervals and the rule

The contact interval is the waiting time from the start of the infector's infectious period until the infector would infect a given contact, if that contact is still susceptible and the infector is still infectious.
A shorter contact interval means more transmission.
It differs from the generation time, which runs from the infector's infection and is observed only for contacts that were infected.

When the contact interval depends only on fixed characteristics of the two people, give a function `(infector, susceptible) -> Distribution`, as the [households tutorial](@ref "The pairwise likelihood") shows.
For anything more, [`PairKernel`](@ref) describes the rule for each pair (the transmission kernel, called the rule below): a contact interval that depends on when the infector was infected, a contact rate that changes on the calendar, and characteristics or events recorded on each person during the outbreak.

## Covariates and the infector's infection date

Here each person has a fixed covariate, such as a relative risk score, and `covariates[3]` is person 3's value.
The contact interval is exponential, with a mean that depends on the susceptible's covariate and on the day the infector was infected:

```math
\text{mean contact interval} = \exp(0.1 \times \text{infector's infection day} + 0.2 \times \text{susceptible's covariate})
```

Positive coefficients lengthen the contact interval, so people with higher covariate values are less likely to be infected, and infectors infected later transmit more slowly.

`PairKernel` takes a function of `context`: `context.infector` and `context.susceptible` are the two people's numbers, and `context.infector_infection_time` is the day the infector was infected.
The network below has three people, all connected: `adjacency[1] = [2, 3]` says person 1 is in contact with persons 2 and 3.

```@example contextual
using EpiBranch, Distributions, Random

covariates = [0.5, 1.0, 1.5]
kernel = PairKernel(context -> Exponential(exp(
    0.1 * context.infector_infection_time +
    0.2 * covariates[context.susceptible])))

# infectious 0.75 days after infection, recovered 5 days later
progression = [Transition(:infectious; delay = 0.75),
    Transition(:recovered; from = :infectious, delay = 5.0, terminal = true)]
adjacency = [[2, 3], [1, 3], [1, 2]]
network_model = ModelSpec(NetworkProcess(adjacency, kernel); progression)
network_state = simulate(network_model; rng = Xoshiro(233))
network_data = network_infections(network_state, network_model)
loglikelihood(network_data, network_model)
```

[`network_infections`](@ref) extracts who was infected and when, the data the likelihood needs.
The printed number is the log-likelihood of that outbreak under the model, which fitting compares across parameter values.
The same rule works for a household model, with `HouseholdProcess([3], kernel)` and `household_infections`.
The contact interval is measured from the start of the infectious period, not from `context.infector_infection_time`.

## Fitting

To estimate parameters such as the coefficients above, evaluate the likelihood at candidate values and maximise it, or sample from the posterior.
[`compile_contact_pairs`](@ref) prepares the contact structure once, so that repeated evaluations are fast.
Each evaluation reads the infection times from the data it is given, so unobserved infection times can be estimated alongside the other parameters:

```@example contextual
layout = compile_contact_pairs(network_data)
pairwise_surv_loglik(kernel, network_data, layout)
```

The result matches the log-likelihood printed above.
Gradients with respect to the parameters and the infection times are available for gradient-based fitting, such as Hamiltonian Monte Carlo in Turing, provided the contact interval distribution supports them.

## A policy starting on a calendar day

To change transmission from a fixed date, such as a lockdown, give the rule a `calendar`.
Transmission is multiplied by a factor that depends on the calendar day.
[`Steps`](@ref) gives a factor that changes at given days: `Steps([3.0], [0.4, 0.1])` is 0.4 before day 3 and 0.1 from day 3, one more value than there are change days.

The rule's own distribution, `Exponential(1.0)`, has a constant rate of 1 per day, and the calendar factor sets the actual rate.
A policy can change transmission partway through someone's infectious period.
For a person infectious from day 2, with 0.4 per day before day 3 and 0.1 per day after, the cumulative hazard of infecting a given contact by day 4 is 0.4 × 1 + 0.1 × 1 = 0.5.
Simulation and the likelihood both compute this exactly:

```@example calendar
using EpiBranch, Distributions, Random
using SurvivalDistributions

kernel = PairKernel(context -> Exponential(1.0); calendar = Steps([3.0], [0.4, 0.1]))
interval = EpiBranch.pair_kernel(kernel, 1, 2, 0.0, 2.0)   # infectious from day 2
SurvivalDistributions.cumhazard(interval, 2.0)             # hazard from day 2 to day 4
```

A network simulation with this rule and its likelihood:

```@example calendar
progression = [Transition(:infectious; delay = Uniform(0.4, 0.8)),
    Transition(:recovered; from = :infectious, delay = 4.0, terminal = true)]
adjacency = [[2, 3], [1, 3], [1, 2]]
model = ModelSpec(NetworkProcess(adjacency, kernel); progression)
state = simulate(model; rng = Xoshiro(234))
data = network_infections(state, model)
loglikelihood(data, model)
```

The likelihood takes the start of each infectious period as given in the data, so unobserved latent periods must be estimated as parameters.

To give each pair its own policy date, return both the distribution and the calendar from the function, as `(profile = ..., calendar = ...)`; this replaces the rule's shared `calendar` for that pair.
A calendar cannot be added to a list of distributions set per network edge: look up the pair's distribution inside a `PairKernel` instead.

## A seasonal contact rate

[`Seasonal`](@ref) is the smooth schedule the package provides, rising and falling once a year around a peak day:

```@example calendar
seasonal_kernel = PairKernel(context -> Exponential(4.0);
    calendar = Seasonal(amplitude = 0.6, peak_day = 30.0))
seasonal_model = ModelSpec(NetworkProcess(adjacency, seasonal_kernel); progression)
seasonal_state = simulate(seasonal_model; rng = Xoshiro(235))
loglikelihood(network_infections(seasonal_state, seasonal_model), seasonal_model)
```

Simulation draws contact intervals by inverting that same integrated hazard, which keeps the simulation consistent with its likelihood.
A plain function `t -> multiplier` is read as a smooth schedule too, for seasonal forcing of any other shape.
For a schedule with its own type, such as two peaks a year, see [A calendar of your own](@ref).

## Characteristics recorded during simulation

Transmission can depend on characteristics each person is given during simulation.
Here each person has a random contact level, and the mean contact interval between two people is the sum of their two levels.
The `state` argument is a function that picks out what the rule needs from each person, and the rule takes the pair's `context`, the infector's record (`source`) and the susceptible's record (`target`).

```@example stateful
using EpiBranch, Distributions, Random

# each person gets a contact level between 0.5 and 1.5
attributes = (rng, ind) -> (ind.state[:contact_scale] = rand(rng, Uniform(0.5, 1.5)))
# the record the rule reads for each person
project(ind) = (scale = ind.state[:contact_scale]::Float64,)
# source = infector, target = susceptible
contact_law(context, source, target) = Exponential(source.scale + target.scale)
kernel = PairKernel(contact_law; state = project, watches = (:contact_scale,))
adjacency = [[2, 3], [1, 3], [1, 2]]
progression = [Transition(:recovered; delay = 5.0, terminal = true)]
model = ModelSpec(NetworkProcess(adjacency, kernel); attributes, progression)
state = simulate(model; initial_cases = [1], rng = Xoshiro(235))
```

### Transmission that changes during the infectious period

A case's transmission can change during its infectious period: a post-exposure vaccine dose takes effect, or symptoms begin and the case is isolated.
`watches` lists the variables in `ind.state` whose changes make the simulation update the timing of that case's future contacts.
In the example above that is `:contact_scale`.

!!! warning "List every variable the `state` function reads in `watches`"
    If a variable the `state` function reads is missing from `watches` and changes during the outbreak, the simulation stops with an error naming the route.
    List every variable the function reads, even one that nothing in your current model changes, so that adding an intervention later does not stop the run.
    A `state` function that reads none, such as one that looks a value up by the person's number, takes `watches = ()`.

A rule that reads the vaccination date recorded by [`RingVaccination`](@ref) or the onset date recorded by [`clinical_presentation`](@ref) lists `:vaccination_time` or `:onset_time` in `watches`.
[`EpiBranch.watched_records`](@ref) shows what a rule watches.
Take care that such a rule reads the date of the event, not whether it ever happened: the [checklist](@ref "Checklist for time-varying transmission") explains why.

### The likelihood with recorded characteristics

After simulation, [`record_kernel`](@ref) extracts each person's record, and the same rule then gives the likelihood:

```@example stateful
data = network_infections(state, model)
recorded = record_kernel(kernel, state)
layout = compile_contact_pairs(data)
pairwise_surv_loglik(recorded, data, layout)
```

For observed data, build `PairKernel(contact_law; state = records)` directly from a list of measured characteristics, one record per person.
When the characteristics are unobserved or depend on parameters being fitted, rebuild the rule from the current records at each likelihood evaluation; the prepared `layout` can be reused.
The likelihood throws an error for a rule with a `state` function whose records have not been extracted, unless the infection data hold the times the function reads, as in the next section.

## Infectiousness timed from symptom onset

If infectiousness starts at symptom onset, give the process `from = :onset`, for example `NetworkProcess(adjacency, kernel; from = :onset)`, and give cases an onset with [`clinical_presentation`](@ref).
Simulation and the likelihood then both measure the contact interval from each case's onset, and an ordinary distribution is enough.

A rule can also read the onset itself, listing `:onset_time` in `watches`.
For the likelihood, the onset dates go into the infection data alongside the infection times, with `network_infections(state, model; host_times = (:onset_time,))`.
When onsets are not observed, they are estimated alongside the infection times: rebuild the infection data with the current onsets at each evaluation; the rule stays the same.

## A policy triggered during an outbreak

A policy can start when the outbreak reaches a threshold, such as a number of cumulative cases.
An intervention records the policy date on each person and the rule returns a calendar that switches on it; [Policy triggered by the outbreak](@ref) writes one, with its likelihood.

## Checklist for time-varying transmission

Simulation and the likelihood both rely on a few rules.
A model that breaks them still runs, but fits a different model from the one you meant.

- Transmission at time t may depend only on what has happened up to time t. Use the date of an event, not a flag for whether it ever happened: a flag saying "vaccinated" by the end of the outbreak would also reduce transmission before the dose was given.
- The `state` function and the rule must only read values, never change them. Changes to people, such as a vaccination or a policy date, belong in interventions or in the natural history.
- Keep every date your rule needs. [`record_kernel`](@ref) extracts only what the `state` function returns at the end of the simulation, and cannot recover a value that was later overwritten.
- Do not count an effect twice. If an intervention already reduces transmission, for example a leaky [`Isolation`](@ref), do not reduce it in the rule as well.
- The likelihood here covers transmission only, given the recorded histories. If characteristics or intervention assignments are random, their own probability models must be added for a joint model.
- Unobserved quantities, such as infection or onset dates, must be estimated alongside the other parameters or integrated out. Anything that depends on them, such as the trigger date of an outbreak-driven policy, must be recalculated at each likelihood evaluation.
- The rule cannot use future outcomes, such as when the susceptible will eventually be infected, or read them from an outside table.
- Infections from outside the network or households, such as community introductions, use `IntroductionHazard` (see [Community introductions](@ref)). The rules on this page describe transmission within the network or household.
