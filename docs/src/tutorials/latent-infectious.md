# Latent and infectious periods

By default a case can transmit from the moment it is infected, with the timing of its secondary cases given by the generation time. Where you know the natural history instead, transmission can start after a latent period and stop at recovery or death. This page builds that from a latent period, an infectious period and a contact interval, then shows the [`Infectiousness`](@ref) window underneath, which also gives several sources of transmission, such as community and funeral.

## From a latent and infectious period

[`transmission_timing`](@ref) builds the timing from a `latent_period` (infection until the case becomes infectious), an `infectious_period` (until it recovers) and a `contact_interval` (the days after a case becomes infectious at which it makes a contact, drawn independently of the infectious period). It returns the `Transition`s for `:infectious` and `:recovered` as `progression`, and the [`Infectiousness`](@ref) window that opens at `:infectious` and closes at `:recovered` as `window`. The window goes to the [`BranchingProcess`](@ref) and the progression to the [`ModelSpec`](@ref):

```@example latent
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

```@example latent
implied_R(contacts, contact_interval, infectious)
```

This is 2.17, against 2.5 contacts. The `offspring` form instead keeps the mean and dispersion of the number of secondary cases exactly as given, and conditions each contact time to fall inside the infectious period rather than dropping it (see [`transmission_timing`](@ref)).

To check what a simulation produced, [`realised_generation_intervals`](@ref) returns the days from each infector's infection to the infection of each case it infected, for every case except the index cases. Compare their mean with the generation time put in, which is the latent period plus the contact interval. Compare the ratio of cases in successive generations with `implied_R`. Bounding the run by `max_generations` rather than `max_cases` leaves every case's contacts complete:

```@example latent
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

## Infectiousness windows

An `Infectiousness` window is a source of secondary cases tied to a stretch of the case's natural history. `transmission_timing` returns one, and you can build it yourself:

```julia
Infectiousness(offspring; from = :infection, until = (), kernel = NoGenerationTime())
```

- **`offspring`**: how many contacts this source makes. It is a `Distribution`, or a function `(rng, ind) -> n` of the case, giving one count per type in a multi-type model. A function that already knows when each contact falls can return an [`OffspringTimes`](@ref) instead of `n`, giving the times directly and skipping `kernel`.
- **`from`**: the state at which the window opens. `:infection` (the default) is the infection time. Any other state `s` is read from the person's `<s>_time` value, so `from = :infectious` reads `:infectious_time`. The window contributes nothing until that time is set.
- **`kernel`**: the contact interval, measured from the `from` time. Each contact happens at the `from` time plus a draw from `kernel`. `NoGenerationTime()` places every contact at the `from` time itself.
- **`until`**: the states that end the window, each read from `<s>_time` on the infector. The earliest of them closes it, and a contact at or after that time does not transmit, because the infector was removed first.

The state times come from clinical transitions: `Transition(:state; from, delay)` records `:state` and `:state_time`. The model above, written by hand, is a progression and a window:

```@example latent
progression = [
    Transition(:infectious; from = :infection, delay = latent),
    Transition(:recovered; from = :infectious, delay = infectious, terminal = true),
]
window = Infectiousness(contacts; from = :infectious, until = (:recovered,),
    kernel = contact_interval)
by_hand = ModelSpec(BranchingProcess(window); progression = progression)
```

The window opens when the case becomes infectious and closes at recovery. The end of the window is a risk like any intervention's, so isolation, tracing and vaccination combine with it. Isolation comes from the `Isolation` intervention, not from a state in `until`.

The default single window, with `from = :infection`, `until = ()` and a generation-time `kernel`, is the plain branching process.

!!! warning "Do not count the infectious period twice"
    Whether `until` is empty changes what `kernel` means. With `until = ()` nothing removes the case, so `kernel` is the generation time. With states in `until`, `kernel` is the contact interval, and the generation time results from contacts racing against removal. Giving a generation time *and* a recovery state in `until` for the same window counts the infectious period twice; use one or the other.

## Several windows

A case can have several windows with different timing and ends. Here community transmission runs from becoming infectious until recovery or death, and a second source acts at the funeral of a case who dies. Each window has a `name`, so that an intervention can act on one and leave the other open:

```@example latent
progression = [
    Transition(:infectious; from = :infection, delay = latent),
    Transition(:died; from = :infectious, delay = Gamma(4.0, 2.0),
        probability = 0.6, terminal = true),
    Transition(:recovered; from = :infectious, delay = Gamma(5.0, 2.0), terminal = true),
    Transition(:buried; from = :died, delay = 2.0),
]
community = Infectiousness(NegBin(1.2, 0.5); name = :community, from = :infectious,
    until = (:recovered, :died), kernel = Exponential(4.0))
# A case who recovers never opens the funeral window. Listing :recovered in
# `until` only says so, which stops the check for an unended terminal state
# from warning.
funeral = Infectiousness(Poisson(0.5); name = :funeral, from = :died,
    until = (:buried, :recovered), kernel = Uniform(0.0, 2.0))
with_funerals = ModelSpec(BranchingProcess(community, funeral); progression = progression)

outbreak = simulate(with_funerals; n_initial = 20, max_generations = 3, rng = StableRNG(3))
outbreak.cumulative_cases
```

Each window draws its own secondary cases, times them from its own `from` state and is ended by its own `until` states. Two limits:

- The analytical functions (`single_type_offspring`, the chain-size distributions) need a single window. With several windows the number of secondary cases is a mixture (community contacts for everyone, plus funeral contacts for those who die) with no closed form, so such models are for simulation only.
- If no transition records a window's `from` state, the window never opens. Building the `ModelSpec`, or simulating the bare process, warns when this can be detected.

For a seasonal or other time-varying rate, see [Covariates and time-varying transmission](covariate-transmission.md). To make some cases more or less infectious, see [Making cases more or less infectious](infectiousness.md). Several routes on a network are in [Network models](networks.md#Several-routes-at-once).
