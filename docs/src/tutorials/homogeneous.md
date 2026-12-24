# Homogeneous models

How large does an epidemic get in a closed population, once it starts running
out of people to infect? `HomogeneousProcess` is a stochastic SIR or SEIR
model in a finite, well-mixed population: everyone is equally likely to meet
everyone else, and each infectious person exerts the same force of infection
on every susceptible. As susceptibles are used up, transmission slows and the
epidemic stops at a final size below the population size.

## Homogeneous model or branching process

A [`BranchingProcess`](@ref) assumes an unlimited supply of susceptibles: each
case's expected number of secondary cases stays at R however large the
outbreak gets. That is a good description of the early phase, of small
outbreaks, and of outbreaks brought under control before they reach a
noticeable share of the population. Choose `HomogeneousProcess` when depletion
of susceptibles matters: a closed population such as a ship, a
school, a care home or a small island, or any question about the final size,
the peak or the end of an epidemic that is not contained.

The two models are parameterised differently. A branching process takes the
reproduction number R0 directly. `HomogeneousProcess` takes the transmission
rate β, the rate per day at which one infectious person makes contacts that
would infect a susceptible. The two are linked by R0 = β × mean infectious
period in days.

## Defining a model

Two pieces describe the outbreak. The transmission process holds β and the
population size N. The `progression` holds the natural history, here only the
infectious period: a recovery event, timed from infection, with
`terminal = true` marking it as the case's final outcome. `simulate` starts
the outbreak with `n_initial` index cases at day 0. A call that starts with a
semicolon, `HomogeneousProcess(; ...)`, takes only named arguments.

```@example homogeneous
using EpiBranch
using Distributions
using StableRNGs

model = ModelSpec(HomogeneousProcess(; transmission_rate = 2.0, population_size = 3000);
    progression = [Transition(:recovered; from = :infection,
        delay = Exponential(1.0), terminal = true)])

state = simulate(model; n_initial = 5, rng = StableRNG(1))
state.cumulative_cases
```

`state` holds the simulated outbreak, and `cumulative_cases` is its final
size: the number of people ever infected. Here β = 2 per day and the
infectious period is exponential with mean 1 day (`Exponential(θ)` has mean
θ), which gives R0 = 2. Each susceptible receives infectious contacts at rate β/N from
each infectious person.

[`linelist`](@ref) returns a table (a `DataFrame`, the Julia equivalent of an
R data frame) with one row per case, including the day of infection and of
recovery:

```@example homogeneous
df = linelist(state)
first(df, 5)
```

The attack rate is the proportion of the population infected. At
R0 = 2 a major outbreak infects about 80% of the population, the value the
deterministic final-size equation `z = 1 - exp(-R0 z)` gives:

```@example homogeneous
N = 3000
round(count(is_infected, individuals(state)) / N, digits = 2)
```

The simulated attack rate is close to the final-size prediction. With 5 index
cases a major outbreak is almost certain; starting from a single case, some
simulations die out early by chance.

## An exposed period

Adding an `:infectious` event between infection and the start of
infectiousness turns the SIR model into an SEIR one. The recovery event is
then timed from the start of infectiousness, `from = :infectious`. Here the
latent period has a mean of 2 days and the infectious period a mean of 4 days.
The final size depends on β and the infectious period. The latent period
changes only the timing: a case can infect others only once its
latent period has passed.

```@example homogeneous
seir = ModelSpec(HomogeneousProcess(; transmission_rate = 2.0, population_size = 3000);
    progression = [
        Transition(:infectious; from = :infection, delay = Exponential(2.0)),
        Transition(:recovered; from = :infectious,
            delay = Exponential(4.0), terminal = true)])
seir_state = simulate(seir; n_initial = 10, rng = StableRNG(3))
seir_df = linelist(seir_state)
first(seir_df[:, [:id, :date_infection, :date_infectious, :date_recovered]], 5)
```

Each case's line-list row now has the day it became infectious as well as the
day it was infected. The model takes the start of infectiousness from the
natural history: the `:infectious` event when there is one, otherwise the
moment of infection. Symptom onset, hospital admission and death can be added
as further events, as for a [`BranchingProcess`](@ref) (see
[Clinical transitions](transitions.md)), and appear as their own line-list
columns.

## Isolation shortens the outbreak

An isolated case stops contributing to the force of infection. One way to
model this is an `:isolated` event in the natural history: like recovery or
death, it ends the case's infectious period. Here each case isolates one day
after infection. Most cases would not yet have symptoms by then. The
scenario stands for very effective case finding.

The same population runs to a large outbreak when nothing intervenes:

```@example homogeneous
baseline = ModelSpec(
    HomogeneousProcess(; transmission_rate = 2.0, population_size = 2000);
    progression = [Transition(:recovered; from = :infection,
        delay = Exponential(1.0), terminal = true)])

isolating = ModelSpec(
    HomogeneousProcess(; transmission_rate = 2.0, population_size = 2000);
    progression = [
        Transition(:recovered; from = :infection,
            delay = Exponential(1.0), terminal = true),
        Transition(:isolated; from = :infection, delay = 1.0)])

# repeat each simulation with 30 different random seeds
base_sizes = [simulate(baseline; n_initial = 5, rng = StableRNG(s)).cumulative_cases
              for s in 1:30]
iso_sizes = [simulate(isolating; n_initial = 5, rng = StableRNG(s)).cumulative_cases
             for s in 1:30]

println("Mean size, no isolation:   ", round(mean(base_sizes), digits = 1))
println("Mean size, with isolation: ", round(mean(iso_sizes), digits = 1))
```

Isolating each case a day after infection cuts the mean infectious period from
1 day to about 0.63 days. R0 falls from 2 to about 1.3 and the outbreaks are
much smaller. The [`Isolation`](@ref) intervention, with isolation a delay
after symptom onset, works with this model too.

## Partial protection

Many controls reduce transmission without removing anyone from it: a vaccine
that halves the chance of infection, or isolation that people only partly
keep to. If a fraction p of infectious contacts is blocked, the force of
infection is multiplied by (1 - p).

Relative susceptibility and infectiousness, set with
[`transmission_traits`](@ref), work the same way. A relative susceptibility of
0.75 means a person is infected at 75% of the rate of a fully susceptible
person: R0 falls from 2 to 1.5. Relative infectiousness scales how much
each infected person transmits. Either can be a single number for everyone or
a distribution drawn separately for each person; here everyone has a relative
susceptibility of 0.75 in one scenario, and in the other it varies between
people with the same mean (`Beta(0.75, 0.25)` has mean 0.75, with many people
nearly immune and many nearly fully susceptible). Averages are over 200
simulations:

```@example homogeneous
function mean_size(attributes)
    protected = ModelSpec(
        HomogeneousProcess(; transmission_rate = 2.0, population_size = 2000);
        progression = [Transition(:recovered; from = :infection,
            delay = Exponential(1.0), terminal = true)],
        attributes = attributes)
    sizes = [simulate(protected; n_initial = 5, rng = StableRNG(s)).cumulative_cases
             for s in 1:200]
    return round(mean(sizes), digits = 1)
end

println("Mean size, susceptibility 0.75 for everyone: ",
    mean_size(transmission_traits(susceptibility = 0.75)))
println("Mean size, susceptibility varying, mean 0.75: ",
    mean_size(transmission_traits(susceptibility = Beta(0.75, 0.25))))
```

Lower susceptibility gives smaller epidemics than the baseline above. When
susceptibility varies, the most susceptible people tend to be infected first
and the remaining population is less susceptible on average. The final size is
smaller again than with the same mean susceptibility for everyone. At
a relative susceptibility of 0.5, R0 is exactly 1 and outbreaks are no longer
expected to grow.

An [`Isolation`](@ref) that leaves some transmission after isolating
(`post_isolation_transmission > 0`) reduces transmission in the same way.

!!! warning "Contact tracing does not apply"
    [`ContactTracing`](@ref) and [`RingVaccination`](@ref) need named
    contacts, which a well-mixed population does not have, and `simulate`
    warns if you include either. [`MassVaccination`](@ref) and
    [`GroupVaccination`](@ref) need none: the first doses the whole
    population before the race starts, and the second finds a case's group
    through its `group_key` rather than through a contact, so both work here.
    Isolation, reduced susceptibility or infectiousness, and events in the
    natural history all apply too. To model existing protection rather than a
    rollout, lower susceptibility with `transmission_traits` instead.

!!! note "Stopping the simulation"
    A `HomogeneousProcess` runs until no one is infectious or until
    `max_time`, whichever comes first. The `max_cases` and `max_generations`
    keyword shortcuts are disabled by default. A run continues to
    extinction or `max_time` unless an explicit value or a `stopping_rules`
    entry sets a cap.

!!! note "How the simulation works"
    The simulation gives the exact stochastic SIR final-size distribution in
    continuous time, with an infection time for every case.

## Large populations

Simulating every person is exact but its cost grows with the outbreak. [Daily counts without individuals](count-simulation.md) gives the daily counts of a branching process without simulating each person.

## Mixing between groups

`HomogeneousProcess` gives every pair of people the same contact rate. Age bands, income groups or spatial patches often contact each other at different rates, and [`MixingProcess`](@ref) lets the rate depend on the groups of the two people. It runs the same simulation, so interventions, natural history and line lists work as they do above. For a branching process with several types of case, see [Multi-type models](multi-type.md); for contact networks and households, see [Network models](networks.md) and [Household models](households.md).

You give `MixingProcess` two things:

- **`mixing_by`**: a tuple of the names of values each person already has, such as `:age_band` or `:patch`. A person's group is the tuple of those values. With `mixing_by = ()` everyone is in one group, which gives back the homogeneous model.
- **`rate(from, to)`**: the rate at which one infectious person in group `from` contacts one person in group `to`. Homogeneous mixing is `β/N` for every pair. Given a contact matrix `M[b, a]`, the mean rate at which one infectious person in group `a` contacts the people of group `b` between them, the rate for each pair is `M[b, a] / n[b]`, where `n[b]` is the size of group `b`.

!!! note "Groups are always tuples"
    A group is the tuple of `mixing_by` values even when there is one characteristic. Under `mixing_by = (:age_band,)` a person in band `b` has group `(b,)`, and `rate` reads the band with `group[1]`.

The population below has two age bands of equal size and an asymmetric contact matrix, with the younger band mixing far more. Passing the band sizes as `Population(n)` makes the process write each person's `:age_band`, so the bands have exactly those sizes:

```@example homogeneous
group_sizes = [1000, 1000]
contact_matrix = [3.0 0.5;
                  0.5 0.5]
rate = (from, to) -> contact_matrix[to[1], from[1]] / group_sizes[to[1]]

mixing_model = ModelSpec(
    MixingProcess(; population = Population(group_sizes), mixing_by = (:age_band,), rate);
    progression = [Transition(:recovered; from = :infection,
        delay = Exponential(1.0), terminal = true)])
mixing_state = simulate(mixing_model; n_initial = 5, rng = StableRNG(1))

attack_rate(band) = count(ind -> ind.state[:age_band] == band && is_infected(ind),
    individuals(mixing_state)) / group_sizes[band]
(band_1 = attack_rate(1), band_2 = attack_rate(2))
```

Band 1 is contacted more often and has the higher attack rate.

To draw each person's band from a distribution instead, so that the sizes vary between runs, pass `Population(N)` and set `:age_band` in the model's `attributes`, for example with `rand(rng, 1:2)`. An attribute that also writes `:age_band` next to given band sizes is an error.

### Checking the set-up

Giving every pair the rate `β/N` should reproduce the homogeneous model, whatever the bands:

```@example homogeneous
recovery = [Transition(:recovered; from = :infection, delay = Exponential(1.0), terminal = true)]
equal_rates = ModelSpec(
    MixingProcess(; population = Population(group_sizes), mixing_by = (:age_band,),
        rate = (from, to) -> 2.0 / 2000);
    progression = recovery)
one_group = ModelSpec(HomogeneousProcess(; transmission_rate = 2.0, population_size = 2000);
    progression = recovery)

mean_final_size(m) = mean(s.cumulative_cases
    for s in simulate(m, 50; n_initial = 5, rng = StableRNG(2))) / 2000
(equal_rates = mean_final_size(equal_rates), homogeneous = mean_final_size(one_group))
```

The two final sizes agree up to simulation noise.

### More groups

Give people a second characteristic, say `:ses`, and pass `mixing_by = (:age_band, :ses)`. `rate` then receives `(band, ses)` tuples, so it can be a full matrix over every combination, or a product of an age matrix and an SES matrix when the two contact independently.

### What applies

Every contact is between two named people, so interventions, per-person susceptibility and infectiousness, and risks that read the infector, such as leaky isolation, apply as on the homogeneous model. The rate is fixed for the whole run: a force of infection that is not proportional to the number infectious cannot be written this way.
