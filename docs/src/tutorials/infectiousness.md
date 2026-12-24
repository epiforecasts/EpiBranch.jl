# Making some cases more or less infectious

Every route below sets one quantity: the rate at which a case infects others at each time since its infection. That rate is a baseline, multiplied by a factor for the person and by factors that events switch on. The package has four places to set it. Which one applies depends on what makes the case different.

| What makes the case different? | Where to set it |
|---|---|
| A property known when the case is created (age, or whether it is asymptomatic), acting for the whole infection | [`transmission_traits`](@ref)`(infectiousness = ...)` |
| The state of its disease, such as only between onset and recovery, or at a funeral | [`Infectiousness`](@ref) windows (`from`, `until`, `name`) |
| An event that happens later (isolation, quarantine, tracing, vaccination) | an intervention, through [`transmission_risks`](@ref EpiBranch.transmission_risks) and [`competing_risk`](@ref EpiBranch.competing_risk) |
| When in the infection transmission happens, rather than how much | the generation time, or an `Infectiousness` window's `kernel` |

## Fixed at infection: `transmission_traits`

`transmission_traits(infectiousness = ...)` draws a factor once, when the case is created, and scales onward transmission by it for the whole infection. The factor can be a number, a distribution or a function `(rng, ind) -> value` that reads what is already known about the case. Asymptomatic cases half as infectious throughout:

```julia
attributes = [
    clinical_presentation(
        incubation_period = LogNormal(1.5, 0.5), prob_asymptomatic = 0.3,
    ),
    transmission_traits(
        infectiousness = (rng, ind) -> ind.state[:asymptomatic] ? 0.5 : 1.0,
    ),
]
```

The factor cannot depend on anything that happens after the case is created. For that, use an intervention.

## Tied to disease state: `Infectiousness` windows

An [`Infectiousness`](@ref) window says between which states of the natural history a case transmits by one route, with its own offspring distribution. A case that transmits only once infectious, or by a funeral route after death, is described here. Several windows with different names give several routes.

## Triggered by an event: interventions

An intervention reduces transmission from the time an event occurs, through its `transmission_risks` and `competing_risk` methods. [`Isolation`](@ref) and quarantine work this way: the factor applies from isolation onwards. A case traced at day 4 and made half as infectious from then on needs an intervention, because `transmission_traits` cannot see the tracing. [Writing an intervention](writing-interventions.md) explains how to write one, and [Isolation and contact tracing](interventions.md) covers the existing ones.

## About timing: the generation time

The generation time, or the `kernel` of an `Infectiousness` window, can be any distribution or any function `ind -> Distribution`. It sets when the infections of a case happen. With no `until`, it changes the timing of infections and leaves their number unchanged. With `until`, the kernel is the contact interval and also changes how many infections fall inside the window. A kernel measured from a later state drops contacts that fall before infection. Isolation likewise truncates the infections of a case by their timing. Use the kernel for infectiousness that peaks early or late, or that differs between people in its timing.

## Timing from a latent and infectious period

Transmission can be timed by a generation time, the days from a case's infection to each of its secondary infections. Where you know the natural history instead, [`transmission_timing`](@ref) builds the timing from it: a `latent_period` (infection until the case becomes infectious), an `infectious_period` (until it recovers) and a `contact_interval` (the days after a case becomes infectious at which it makes a contact, drawn independently of the infectious period). It returns the `Transition`s for `:infectious` and `:recovered` as `progression`, and the [`Infectiousness`](@ref) window that opens at `:infectious` and closes at `:recovered` as `window`. The window goes to the [`BranchingProcess`](@ref) and the progression to the [`ModelSpec`](@ref):

```@example infectiousness
using EpiBranch
using Distributions
using StableRNGs
using Statistics

contacts = NegBin(2.5, 0.16)
latent = LogNormal(1.6, 0.5)           # infection to infectious: mean about 5.6 days
infectious = Gamma(5.0, 2.0)           # infectious to recovered: mean 10 days
contact_interval = Exponential(4.0)    # infectious to each contact: mean 4 days

timing = transmission_timing(contact_interval; contacts = contacts,
    latent_period = latent, infectious_period = infectious)
model = ModelSpec(BranchingProcess(timing.window); progression = timing.progression)
```

With `contacts`, a case makes that many contacts if it stayed infectious long enough, and any whose time falls after recovery is dropped. The reproduction number is therefore below `mean(contacts)`. [`implied_R`](@ref) gives the value it takes, the mean number of contacts times the probability that a contact interval falls before the infectious period:

```@example infectiousness
implied_R(contacts, contact_interval, infectious)
```

This is 2.17, against 2.5 contacts. The `offspring` form instead keeps the mean and dispersion of the number of secondary cases exactly as given, and conditions each contact time to fall inside the infectious period rather than dropping it (see [`transmission_timing`](@ref)).

To check what a simulation produced, [`realised_generation_intervals`](@ref) returns the days from each infector's infection to the infection of each case it infected, for every case except the index cases. Compare their mean with the generation time put in, which is the latent period plus the contact interval. Compare the ratio of cases in successive generations with `implied_R`. Bounding the run by `max_generations` rather than `max_cases` leaves every case's contacts complete:

```@example infectiousness
state = simulate(model; n_initial = 100, max_cases = nothing,
    max_generations = 4, rng = StableRNG(1))

gi = realised_generation_intervals(state)
ratios = generation_R(state).offspring_ratio
println("Mean generation interval: ", round(mean(gi), digits = 1),
    " days from ", length(gi), " cases; mean put in: ",
    round(mean(latent) + mean(contact_interval), digits = 1))
println("Mean cases per case across generations: ", round(mean(ratios), digits = 2))
```

The realised intervals are shorter than the 9.6 days put in, because recovery removes the contacts that would have come late in a long infectious period. The ratios scatter around `implied_R` rather than around 2.5; with a dispersion of 0.16 a few superspreading cases dominate each generation, and the ratios vary from run to run.

## Combining them

The routes multiply. A case that is asymptomatic (halved by `transmission_traits`), and traced and isolated at day 4 (by an intervention from day 4), transmits at half the baseline until day 4 and at the isolation-reduced rate after it. Use `transmission_traits` for what is true of a case from the start, and an intervention for what is true from an event on; a single factor cannot do both.
