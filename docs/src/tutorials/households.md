# Household models

How far does an infection spread within a household once it gets in, and does
an outbreak of infected households grow or die out? `HouseholdProcess`
simulates transmission within households, and the household reproduction
number R\* and the probability that an introduction dies out follow from it.

The model works as follows:

- The population is divided into households.
- Within a household, every infectious person can infect every susceptible
  person they live with.
- Each person can be infected once, and a household can run out of people to
  infect.
- For each pair of housemates, the time until an infectious person would make
  an infecting contact with the other is drawn from a **contact-interval
  distribution** (passed as the `kernel` argument). The contact interval runs
  from the start of the infector's infectious period to a contact that would
  transmit if nothing intervened ([Kenah,
  2011](https://doi.org/10.1093/biostatistics/kxq068)). It is a waiting time
  for one pair; the generation time and serial interval also depend on the
  latent and infectious periods.
- Transmission happens only if that contact falls inside the infector's
  infectious period. If the infector has recovered by then, or is in
  isolation at the time, the
  contact does not infect.
- Without an `IntroductionHazard`, a simulation starts each household from one
  index case. Infection between households is not simulated person by person:
  it is either summarised by R\* (see
  [Household reproduction number](household-reproduction.md)) or added as
  introductions from the community (`introductions = IntroductionHazard(...)`).
  With a hazard, households are infected only by these introductions,
  some not at all, and its `until` day must be finite.

!!! warning "What isolation means here"
    A household model has a single infectious period per case. Isolating a
    case therefore stops all of their transmission, including to the people
    they live with. Read isolation and quarantine on this model as removal
    from the household, such as hospitalisation or a stay in an isolation
    facility, for as long as the `duration` lasts. A case released while still
    infectious goes back to infecting their housemates. Self-isolation at home, where household transmission continues,
    needs household and community contact as separate routes; see
    [Several routes at once](@ref) on the network page.

## Defining a household model

`HouseholdProcess` takes the size of each household and the contact-interval
distribution. The disease timeline is a `progression` of
[`Transition`](@ref)s, attached with a [`ModelSpec`](@ref).

```@example households
using EpiBranch
using Distributions
using StableRNGs

# fill(4, 300) is a list of 300 fours: 300 households of four people
model = ModelSpec(HouseholdProcess(fill(4, 300), Weibull(1.5, 3.0));
    progression = [Transition(:recovered; from = :infection, delay = 6.0, terminal = true)])
```

The contact interval is a Weibull distribution with shape 1.5 and scale 3
days, a mean of about 2.7 days. Each case is infectious for 6 days from
infection, long enough to infect most housemates.

## Simulating

[`simulate`](@ref) runs the outbreak, and [`linelist`](@ref) turns the result
into a table with one row per case. Each household starts with one index case,
and the outbreak spreads within it.

```@example households
state = simulate(model; rng = StableRNG(1))
df = linelist(state)
(cases = size(df, 1), index_cases = count(df.index),
    secondary_cases = size(df, 1) - count(df.index))
```

There are 300 index cases, one per household, and the secondary cases are the
housemates infected after them.

## The disease timeline

The disease timeline works as for [`BranchingProcess`](@ref):

- a latent period is `Transition(:infectious; from = :infection, …)`;
- the infectious period ends in recovery, marked `terminal = true`;
- symptom onset, testing and other events are further transitions.

Contact intervals are timed from the start of the infectious period: from
becoming infectious if you give a latent period, otherwise from infection.
Each state in the timeline becomes a `date_...` column of the line list.

```@example households
using DataFrames

clinical = ModelSpec(HouseholdProcess(fill(4, 300), Weibull(1.5, 3.0));
    progression = [
        Transition(:infectious; from = :infection, delay = LogNormal(1.2, 0.4)),  # latent period
        Transition(:recovered; from = :infectious, delay = Gamma(6, 1),           # infectious period
            terminal = true)])
names(linelist(simulate(clinical; rng = StableRNG(2))))
```

The latent period `LogNormal(1.2, 0.4)` takes the mean and standard deviation
of the *log* of the delay, giving a median of about 3.3 days. The infectious
period `Gamma(6, 1)` (shape 6, scale 1 day) has a mean of 6 days. The table
gets `date_infectious` and `date_recovered` columns for the two states.


## The reproduction number between households

Spread between households is a branching process of its own, in which the unit is a whole household. [`household_offspring`](@ref) gives the distribution of the number of other households that one infected household infects, [`reproduction_number`](@ref) gives the household reproduction number R\*, and [`extinction_probability`](@ref) gives the probability that one introduction dies out without an epidemic. [Household reproduction number](household-reproduction.md) covers households of different sizes and compositions, interventions, and the comparison with a multi-type branching process.

## Fitting to data

To estimate the contact-interval distribution from who was infected in each household and when, see [Fitting household data](household-fitting.md), or [Fitting household data with unobserved infection times](household-fitting-unobserved.md) when infection times are not observed. [Choosing an inference method](inference-overview.md) compares the options.
